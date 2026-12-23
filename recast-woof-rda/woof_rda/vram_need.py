"""The card memory a 4dvar analysis keeps on the card, sized from its mesh.

The adjoint's tape goes to pinned host memory once the card budget (``--max-vram-gib``) is reached. What cannot go
there is the model and solver state, the observations, the CUDA context and the compiled kernels. This module sizes
that resident part from the mesh, so the 4dvar gate admits a card by what the mesh needs.

THE BREAKAGE THE GATE PREVENTS: an analysis that runs out of card memory after its staging, because the state it must
keep on the card is larger than the card's free memory or than the budget it was given; and an explicit budget larger
than the card, under which the tape never spills and the card runs out. Until 1.2.5 the gate refused any card with
less than a fixed 80 GiB free (the recipe's ``min_vram_gib``), whatever the mesh, so a 32 GB card could never run a
mesh it holds. ``min_vram_gib`` is no longer a floor: below it the tape spills to host memory, which is slower and
not refused.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Optional, Tuple

from .errors import MissingDataError, RefusedInputError

#: Resident card memory of a 4dvar analysis: the kernel stack of the card (stack_gib), FIXED_GIB (the CUDA context,
#: compiled kernels, and working arrays that do not grow with the mesh) and GIB_PER_100K_CELLS per 100,000 cells at 59
#: levels (scaled by the level count): see MEASURED below.
FIXED_GIB = 3.2
GIB_PER_100K_CELLS = 9.5
#: Bytes of the reverse's largest per-thread stack (TEMPO's rain sedimentation) at 59 levels. The driver reserves one for
#: every thread the card can hold at once, so this part depends on the card and not on the mesh.
STACK_FRAME_BYTES = 19952
#: The threads taken for a card that does not say: 188 SMs, the largest of the RTX 50 and RTX PRO series.
UNKNOWN_CARD_THREADS = 188 * 1536
#: Card memory left outside the budget for the CUDA context, cuBLAS/cuFFT work space and allocator slack.
CARD_MARGIN_GIB = 1.0
#: The budget used when none is given, capped at the analysis's long-standing default.
DEFAULT_BUDGET_CAP_GIB = 88.0
REFERENCE_LEVELS = 59
MEASURED = ("RTX 5090, 125,667 cells x 59 levels, 16 Dec 2026: 7 to 8 GiB live between reverse steps and 4.7 GiB for "
            "one step's working arrays (parts, not a whole run at the smallest budget). 22 Dec 2026, 35,879 cells: 4.9 GiB "
            "of kernel stack and 0.7 more outside the pool; whole analyses held at most 11.54 GiB at a budget of 11.5, and "
            "11.30 at 10.8, which is therefore too small")


def stack_gib(card_threads: Optional[int] = None, n_levels: int = REFERENCE_LEVELS) -> float:
    """Card memory (GiB) the driver reserves for the reverse's largest kernel on a card of so many threads."""
    levels = max(1, int(n_levels)) / float(REFERENCE_LEVELS)
    return STACK_FRAME_BYTES * levels * int(card_threads or UNKNOWN_CARD_THREADS) / 1024.0 ** 3


def threads_of(cores: int, compute_cap: str) -> Optional[int]:
    """The threads a card holds at once, from its core count and compute capability; None when they do not tell."""
    try:
        major, minor = (int(x) for x in str(compute_cap).split(".")[:2])
    except ValueError:
        return None
    if int(cores) <= 0 or major < 7:
        return None
    # cores of one SM: 64 on Volta, Turing and the A100, 128 on every later card
    per_sm = 64 if major == 7 or (major, minor) == (8, 0) else 128
    return int(cores) // per_sm * (1024 if major == 7 else 1536)


def card_threads(uuid: Optional[str], compute_cap: str) -> Optional[int]:
    """threads_of the card with this uuid, asked of the driver's library (NVML): no CUDA context is made for it."""
    if not uuid:
        return None
    import ctypes
    import sys
    try:
        lib = ctypes.CDLL("nvml.dll" if sys.platform == "win32" else "libnvidia-ml.so.1")
        if lib.nvmlInit_v2() != 0:
            return None
        try:
            card, n = ctypes.c_void_p(), ctypes.c_uint(0)
            if lib.nvmlDeviceGetHandleByUUID(str(uuid).encode(), ctypes.byref(card)) != 0:
                return None
            if lib.nvmlDeviceGetNumGpuCores(card, ctypes.byref(n)) != 0:
                return None
            return threads_of(int(n.value), compute_cap)
        finally:
            lib.nvmlShutdown()
    except (OSError, AttributeError):
        return None


def card_share_budget_gib(card_total_gib: float, ranks_on_card: int = 1) -> float:
    """The budget of a rank given none: its share of the card (the ranks of the run on that card share it), less
    CARD_MARGIN_GIB. The adjoint engine's tape arena is sized inside it, beside the step scratch and the reverse's
    kernel stack (hbm_adjoint_engine.plan_tape_arena)."""
    return max(0.0, float(card_total_gib) / max(1, int(ranks_on_card)) - CARD_MARGIN_GIB)


#: The global driver's budget given none is the card share, at most this. THE BREAKAGE THIS PREVENTS: above the tape
#: arena's threshold (64 GiB) the 15 km globe with one rank on each 96 GB card ran out of card memory in the TEMPO
#: reverse of the first adjoint, at the card share (94 GiB, the arena 52 GiB) with the kernel stack given back or kept
#: (1.2.8 release box, 18 Dec 2026), and at 92 and 84 on the 1.2.7 box. At 60 it ran (1.2.7 and 1.2.8 boxes). Since
#: 1.2.9 the arena is made after the first reverse step, beside the physics reverse it measured
#: (hbm_adjoint_engine.plan_tape_arena); this goes when the 15 km globe has run with that arena.
GLOBAL_DEFAULT_BUDGET_CAP_GIB = 60.0


def global_default_budget_gib(card_total_gib: float, ranks_on_card: int = 1) -> float:
    """The global driver's budget of a rank given none: card_share_budget_gib, at most GLOBAL_DEFAULT_BUDGET_CAP_GIB."""
    return min(card_share_budget_gib(card_total_gib, ranks_on_card), GLOBAL_DEFAULT_BUDGET_CAP_GIB)


def mesh_size(mesh_receipt_path: Path | str) -> Tuple[int, int]:
    """(cells, levels) from a woof-rda mesh receipt (rc 4 if it is missing, rc 3 if it does not give its cells)."""
    p = Path(mesh_receipt_path)
    if not p.is_file():
        raise MissingDataError(f"Mesh receipt not found: {p}")
    try:
        rec = json.loads(p.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise RefusedInputError(f"mesh receipt {p} is not JSON: {exc}") from None
    if not isinstance(rec, dict) or "nCells" not in rec:
        raise RefusedInputError(f"mesh receipt {p} gives no nCells; write it with `woof-rda mesh-receipt`")
    return int(rec["nCells"]), int(rec.get("nVertLevels", REFERENCE_LEVELS))


def _coeffs(hardware_gates: Optional[Mapping[str, Any]], n_levels: int, threads: Optional[int]) -> Tuple[float, float]:
    hw = hardware_gates or {}
    return (float(hw.get("vram_need_base_gib", FIXED_GIB + stack_gib(threads, n_levels))),
            float(hw.get("vram_need_gib_per_100k_cells", GIB_PER_100K_CELLS)))


def need_gib(n_cells: int, n_levels: int = REFERENCE_LEVELS,
             hardware_gates: Optional[Mapping[str, Any]] = None, threads: Optional[int] = None) -> float:
    """Card memory (GiB) the analysis of this mesh keeps on a card of so many threads, whatever its budget: the
    smallest --max-vram-gib."""
    base, per = _coeffs(hardware_gates, n_levels, threads)
    return base + per * (float(n_cells) / 1.0e5) * (max(1, int(n_levels)) / float(REFERENCE_LEVELS))


def max_cells(free_gib: float, n_levels: int = REFERENCE_LEVELS,
              hardware_gates: Optional[Mapping[str, Any]] = None, threads: Optional[int] = None) -> int:
    """The largest mesh (cells, at n_levels) whose resident need fits a card with free_gib free."""
    base, per = _coeffs(hardware_gates, n_levels, threads)
    room = float(free_gib) - CARD_MARGIN_GIB - base
    if room <= 0.0 or per <= 0.0:
        return 0
    return int(room / per * 1.0e5 * float(REFERENCE_LEVELS) / max(1, int(n_levels)))


def admit(free_gib: float, n_cells: int, n_levels: int = REFERENCE_LEVELS, *,
          max_vram_gib: Optional[float] = None,
          hardware_gates: Optional[Mapping[str, Any]] = None,
          threads: Optional[int] = None) -> Tuple[Optional[str], float, float]:
    """Decide whether a card takes this mesh. Returns (refusal or None, budget GiB to use, need GiB)."""
    need = need_gib(n_cells, n_levels, hardware_gates, threads)
    usable = float(free_gib) - CARD_MARGIN_GIB
    shape = f"{int(n_cells):,} cells x {int(n_levels)} levels"
    if max_vram_gib is not None:
        budget = float(max_vram_gib)
        if budget > usable:
            return (f"--max-vram-gib {budget:.1f} is more than the card's {float(free_gib):.2f} GiB free less "
                    f"{CARD_MARGIN_GIB:.0f} GiB for the CUDA context; the tape would never spill to host memory and the "
                    f"card would run out. Use at most {max(0.0, usable):.1f}", budget, need)
        if budget < need:
            return (f"--max-vram-gib {budget:.1f} is below the {math.ceil(need * 10) / 10:.1f} GiB the mesh ({shape}) keeps on this card "
                    f"(the tape can go to host memory; the model and solver state cannot)", budget, need)
        return None, budget, need
    budget = min(DEFAULT_BUDGET_CAP_GIB, usable)
    if budget < need:
        return (f"{float(free_gib):.2f} GiB free; the mesh ({shape}) keeps {need:.1f} GiB on the card, plus "
                f"{CARD_MARGIN_GIB:.0f} GiB for the CUDA context (the tape can go to host memory; the model and solver "
                f"state cannot). This card holds a mesh of at most {max_cells(free_gib, n_levels, hardware_gates, threads):,} "
                f"cells at {int(n_levels)} levels", budget, need)
    return None, budget, need

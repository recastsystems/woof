"""The card memory pool's peak while a stage runs (WOOF-RDA 1.2.9)."""
from __future__ import annotations

import cupy as cp


class PoolPeak(cp.cuda.MemoryHook):
    """Within ``with PoolPeak() as pk:``, ``pk.delta`` is the most the default memory pool held in use above what it
    held at entry: the room the stage needs on the card beside what was there before it. The reverse's physics stage
    (TEMPO, boundary layer, land, radiation) is measured with it, and the tape arena is sized beside that need."""

    name = "woof_rda_pool_peak"

    def __init__(self) -> None:
        self.pool = cp.get_default_memory_pool()
        self.start = 0
        self.peak = 0

    def __enter__(self) -> "PoolPeak":
        self.start = int(self.pool.used_bytes())
        self.peak = self.start
        return super().__enter__()

    def malloc_postprocess(self, **kwargs) -> None:
        used = int(self.pool.used_bytes())
        if used > self.peak:
            self.peak = used

    @property
    def delta(self) -> int:
        return max(0, int(self.peak) - int(self.start))


def note_physics_reverse(model, nbytes: int) -> None:
    """Keep on the model (and its adjoint engine, if made) the most a physics reverse stage took above its entry; the
    engine takes out an arena made during the stage."""
    nb = int(nbytes)
    eng = getattr(model, "_ad_engine", None)
    if eng is not None and hasattr(eng, "note_physics_reverse"):
        nb = int(eng.note_physics_reverse(nb))
    model._physics_reverse_bytes = max(int(getattr(model, "_physics_reverse_bytes", 0) or 0), nb)

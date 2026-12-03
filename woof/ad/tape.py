"""A step tape: snapshots of named arrays, reversed last-in first-out.

The adjoint of a multi-step run needs, for each step it reverses, the state the
forward step started from.  :class:`StepTape` holds those states as copies of
the arrays (NumPy or CuPy; whatever the caller hands it), under a byte budget.
Going over the budget raises :class:`TapeOverflow` instead of dropping states,
and asking for a snapshot that is not held raises :class:`SnapshotError`.

Pure Python: no compiled library, no CUDA runtime loaded by name.  CuPy arrays
are copied on CuPy's own memory pool.
"""
from __future__ import annotations

__all__ = ["StepTape", "TapeOverflow", "SnapshotError"]


class TapeOverflow(MemoryError):
    """A snapshot would take the tape past its byte budget."""


class SnapshotError(KeyError):
    """A snapshot id that the tape does not hold."""


def _nbytes(arrays) -> int:
    return int(sum(int(a.nbytes) for a in arrays.values()))


class StepTape:
    """Snapshots of named arrays keyed by step, under a byte budget.

    ``push(step, arrays)`` copies the arrays and returns a snapshot id;
    ``pop()`` returns the most recent ``(step, arrays)`` and forgets it;
    ``get(id)`` returns a held snapshot without forgetting it;
    ``restore(id, into)`` copies a held snapshot back into the caller's arrays.
    """

    def __init__(self, max_bytes: int | None = None):
        if max_bytes is not None and max_bytes < 0:
            raise ValueError("max_bytes must be >= 0")
        self.max_bytes = max_bytes
        self._held: dict[int, tuple[int, dict]] = {}
        self._order: list[int] = []
        self._next_id = 0
        self.bytes_held = 0
        self.peak_bytes = 0

    def __len__(self) -> int:
        return len(self._order)

    def push(self, step: int, arrays) -> int:
        size = _nbytes(arrays)
        if self.max_bytes is not None and self.bytes_held + size > self.max_bytes:
            raise TapeOverflow(
                f"step {step}: a {size:,}-byte snapshot would take the tape to "
                f"{self.bytes_held + size:,} bytes, over its budget of {self.max_bytes:,}; "
                "use fewer slots in the checkpoint schedule or a larger budget")
        copies = {name: a.copy() for name, a in arrays.items()}
        sid = self._next_id
        self._next_id += 1
        self._held[sid] = (int(step), copies)
        self._order.append(sid)
        self.bytes_held += size
        self.peak_bytes = max(self.peak_bytes, self.bytes_held)
        return sid

    def get(self, sid: int):
        try:
            return self._held[sid]
        except KeyError:
            raise SnapshotError(f"snapshot {sid!r} is not on the tape (held: {self._order})") from None

    def restore(self, sid: int, into) -> int:
        """Copy snapshot ``sid`` into the arrays of ``into``; return its step."""
        step, copies = self.get(sid)
        missing = sorted(set(copies) - set(into))
        if missing:
            raise SnapshotError(f"snapshot {sid} holds arrays the target lacks: {missing}")
        for name, saved in copies.items():
            target = into[name]
            if target.shape != saved.shape or target.dtype != saved.dtype:
                raise SnapshotError(
                    f"snapshot {sid} array {name!r} is {saved.dtype}{saved.shape}, "
                    f"target is {target.dtype}{target.shape}")
            target[...] = saved
        return step

    def pop(self):
        if not self._order:
            raise SnapshotError("the tape is empty")
        sid = self._order.pop()
        step, copies = self._held.pop(sid)
        self.bytes_held -= _nbytes(copies)
        return step, copies

    def drop(self, sid: int) -> None:
        if sid not in self._held:
            raise SnapshotError(f"snapshot {sid!r} is not on the tape")
        step, copies = self._held.pop(sid)
        self._order.remove(sid)
        self.bytes_held -= _nbytes(copies)

    def clear(self) -> None:
        self._held.clear()
        self._order.clear()
        self.bytes_held = 0

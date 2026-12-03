"""Checkpoint schedule for reversing a run of steps with a fixed number of stored states.

A reverse (adjoint) sweep over ``steps`` model steps needs the forward state at
every step, in reverse order.  Keeping all of them costs ``steps`` states of
memory; keeping ``slots`` of them and recomputing the rest costs forward steps.
The schedule here does the fewest forward steps possible for a given number of
slots.  The bound it meets is the binomial one of

    Griewank, A. (1992). Achieving logarithmic growth of temporal and spatial
    complexity in reverse automatic differentiation. Optimization Methods and
    Software 1, 35-54.
    Griewank, A. and Walther, A. (2000). Algorithm 799: revolve: an
    implementation of checkpointing for the reverse or adjoint mode of
    computational differentiation. ACM Transactions on Mathematical Software
    26(1), 19-45.

and is written here from those results (the cost formula and the fact that the
cost is convex in the split point), not from any published program.

Counting convention.  ``slots`` includes the slot holding the starting state.
A "forward step" is a step run without recording to reach a state; the step
that each reversal records and differentiates is not counted (every schedule
pays exactly ``steps`` of those).  With ``slots >= steps`` the cost is
``steps - 1``; with one slot it is ``steps * (steps - 1) / 2``.

Pure Python, no CuPy: the schedule is a list of actions, and
:func:`run_schedule` drives any model through it with four callbacks.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import comb

__all__ = ["Action", "optimal_advances", "best_split", "schedule", "run_schedule",
           "count_advances", "slots_used"]


@dataclass(frozen=True)
class Action:
    """One step of a schedule.

    kind is one of
      "store"    copy the current state (at ``step``) into ``slot``;
      "restore"  make the state stored in ``slot`` (at ``step``) current;
      "advance"  run forward steps ``step`` .. ``end - 1`` without recording;
      "reverse"  with the current state at ``step``, record that step and run
                 its adjoint (the state is not valid afterwards).
    """
    kind: str
    step: int
    slot: int = -1
    end: int = -1


def _repetitions(steps: int, slots: int) -> int:
    """The smallest r with C(slots + r, slots) >= steps."""
    r = 0
    while comb(slots + r, slots) < steps:
        r += 1
    return r


def optimal_advances(steps: int, slots: int) -> int:
    """The fewest forward steps that reverse ``steps`` steps with ``slots`` slots.

    t(l, s) = r * l - C(s + r, s + 1), with r the smallest integer such that
    C(s + r, s) >= l.  For s = 1 this is l (l - 1) / 2.
    """
    if slots < 1:
        raise ValueError("at least one slot (the starting state) is needed")
    if steps <= 1:
        return 0
    r = _repetitions(steps, slots)
    return r * steps - comb(slots + r, slots + 1)


def _split_cost(steps: int, slots: int, j: int) -> int:
    # advance j, keep that state in a new slot, reverse the right part with
    # one slot fewer, then reverse the left part with all slots again.
    return j + optimal_advances(steps - j, slots - 1) + optimal_advances(j, slots)


def best_split(steps: int, slots: int) -> int:
    """The first checkpoint position (steps from the start) of an optimal schedule.

    The split cost is a sum of functions convex in the split point (each
    t(., s) is piecewise linear with nondecreasing slope r), so its smallest
    value is found by bisection on its forward difference.  Ties go to the
    leftmost point.
    """
    if steps < 2 or slots < 2:
        raise ValueError("a split needs at least two steps and two slots")
    lo, hi = 1, steps - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if _split_cost(steps, slots, mid + 1) < _split_cost(steps, slots, mid):
            lo = mid + 1
        else:
            hi = mid
    return lo


def schedule(steps: int, slots: int) -> list[Action]:
    """The actions that reverse ``steps`` steps using at most ``slots`` stored states.

    Slot 0 holds the starting state and is stored first.  The list meets
    :func:`optimal_advances` exactly.
    """
    if steps < 0:
        raise ValueError("steps must be >= 0")
    if slots < 1:
        raise ValueError("at least one slot (the starting state) is needed")
    out: list[Action] = []
    if steps == 0:
        return out
    current = [0]          # the step the current state is at, or -1 if spent
    out.append(Action("store", 0, slot=0))

    def be_at(step: int, slot: int) -> None:
        if current[0] != step:
            out.append(Action("restore", step, slot=slot))
            current[0] = step

    def advance(start: int, end: int) -> None:
        if end > start:
            out.append(Action("advance", start, end=end))
            current[0] = end

    def reverse_one(step: int, slot: int) -> None:
        be_at(step, slot)
        out.append(Action("reverse", step))
        current[0] = -1

    # Explicit stack instead of recursion: (lo, hi, slot holding lo, slots)
    # work items, plus "release" markers are not needed because slots are
    # assigned by depth: a range's own slot is ``slot`` and its right part
    # gets ``slot + 1``.
    def rev(lo: int, hi: int, slot: int, s: int) -> None:
        stack = [(lo, hi, slot, s)]
        while stack:
            lo, hi, slot, s = stack.pop()
            length = hi - lo
            if length <= 0:
                continue
            if length == 1:
                reverse_one(lo, slot)
                continue
            if s == 1:
                for k in range(hi - 1, lo - 1, -1):
                    be_at(lo, slot)
                    advance(lo, k)
                    out.append(Action("reverse", k))
                    current[0] = -1
                continue
            j = best_split(length, s)
            be_at(lo, slot)
            advance(lo, lo + j)
            if hi - (lo + j) > 1:
                out.append(Action("store", lo + j, slot=slot + 1))
            # LIFO: right part first, then the left part.
            stack.append((lo, lo + j, slot, s))
            stack.append((lo + j, hi, slot + 1, s - 1))

    rev(0, steps, 0, slots)
    return out


def count_advances(actions: list[Action]) -> int:
    """Forward steps the schedule runs (reversals not counted)."""
    return sum(a.end - a.step for a in actions if a.kind == "advance")


def slots_used(actions: list[Action]) -> int:
    """How many distinct slots the schedule stores into."""
    return len({a.slot for a in actions if a.kind == "store"})


def run_schedule(actions, *, save, load, advance, reverse) -> None:
    """Drive a model through ``actions``.

    save(slot, step)      copy the current state into slot
    load(slot, step)      make slot's state current
    advance(step)         run forward step ``step`` without recording
    reverse(step)         record step ``step`` from the current state and run its adjoint
    """
    for a in actions:
        if a.kind == "store":
            save(a.slot, a.step)
        elif a.kind == "restore":
            load(a.slot, a.step)
        elif a.kind == "advance":
            for k in range(a.step, a.end):
                advance(k)
        elif a.kind == "reverse":
            reverse(a.step)
        else:  # pragma: no cover - Action kinds are closed
            raise ValueError(f"unknown action {a.kind!r}")

"""Scalar sub-steps of one rate class's step, on one card or cut into blocks over several.

The fixed step moves its scalars in N passes of dt/N when the vertical Courant number of the scalar step, or the share
of a layer's mass that leaves it in one step, passes 1 (:mod:`woof.hex.scalar_substep`, on by default).  A rate class
steps its scalars over ``rate * dt`` with the same transport, so it needs the same passes, and it needs them first: at
rate 16 on a 48 to 3 km mesh a class step is 300 s.

THE BREAKAGE THIS PREVENTS (0.7.13 and earlier): the class drivers were built after the sub-steps and never given
them, so a class moved its scalars in one pass past a vertical Courant number of 1, where the transport's limiter is
not monotone (on the fixed step such a column once gained 142.5 DU of ozone in an hour, docs/gfs-v17.md).  At top rate 16 on the 48 to 3 km mesh the rate-16 class needs 2 to 4 passes on every one of
its steps.  The earlier full-physics stops at rate 16 on that mesh are not shown to come from this: 0.7.15 ran that
case 15 h with ArWen physics without the passes too.

What differs from the fixed step's passes is the rate interface:

* the halo a pass reads is filled at that pass's times, between the accepted scalars a finer class recorded at the
  start, middle and end of this class's step (:func:`mail_weights`); a coarser class stays frozen at its accepted state;
* a packet the finer class already moved through an interface edge enters this class's cell in N equal shares
  (:func:`packet_share`), and what this class may still take from such a cell in a pass is measured against every
  share that is left, not only the pass's own;
* the blocks of a class cut over several cards agree on the largest count any of them needs (:class:`ClassCount`).

The step-mean mass fluxes and the density of the step are the ones the step already has: the passes read the density
linearly between its start and its end.  A class step that needs one pass runs exactly the launches it ran before.
"""
from __future__ import annotations

import threading
import types
from typing import Any, Sequence

import numpy as np

from . import scalar_substep as _fixed

#: The time inside a pass, as a fraction of it, of each halo round: its start scalars, the two half-step predictors
#: (RK2: stages two and three read the predictor at the middle) and its end.
ROUND_TIMES = (0.0, 0.5, 0.5, 1.0)


def round_time(entry: int, index: int, count: int) -> float:
    """The time of halo round ``entry`` of pass ``index`` of ``count``, as a fraction of the class step."""
    return (index + ROUND_TIMES[entry]) / count


def mail_weights(time: float, *, has_middle: bool) -> tuple[int, int, float, float]:
    """Planes and weights that give a finer class's scalars at ``time`` (0 to 1) of this class's step.

    Its accepted scalars are recorded at the step's start, middle and end; a class that shares this class's step (an
    event tail) records no middle."""
    from .cuda_fullstep_lts_scalars import END, MID, START
    if not 0.0 <= time <= 1.0:
        raise ValueError(f"a scalar pass reads its halo inside the class step, not at {time} of it")
    if not has_middle:
        a, b, share = START, END, time
    elif time <= 0.5:
        a, b, share = START, MID, 2.0 * time
    else:
        a, b, share = MID, END, 2.0 * time - 1.0
    if share == 0.0:
        return a, a, 1.0, 0.0
    if share == 1.0:
        return b, b, 1.0, 0.0
    return a, b, 1.0 - share, share


def pass_spec(time: float, *, me: int, direct: Sequence[bool], depth: int, truth_plane: int) -> tuple[Any, Any]:
    """The mailbox planes and weights class ``me`` reads its scalar halo from at ``time`` of its step."""
    from .cuda_fullstep_lts_active import MAX_CLASSES, _WRITE
    from .cuda_fullstep_lts_scalars import SCALAR_PLANES
    spec = np.zeros(4 * MAX_CLASSES, dtype=np.int32)
    weight = np.zeros(2 * MAX_CLASSES, dtype=np.float32)
    weight[0::2] = 1.0
    for other in range(len(direct)):
        distance = other - me
        if distance == 0 or distance > depth:
            continue
        row = spec[4 * other:4 * other + 4]
        row[0] = _WRITE
        if distance < 0:
            row[1:] = truth_plane
            continue
        base = (distance - 1) * SCALAR_PLANES
        a, b, wa, wb = mail_weights(time, has_middle=bool(direct[other]))
        row[1], row[2] = base + a, base + b
        weight[2 * other], weight[2 * other + 1] = wa, wb
    return spec, weight


def packet_share(part: tuple[int, int], register: Any, coefficients: Any) -> tuple[Any, Any]:
    """What pass ``part`` of a class step takes of the finer class's packets, and the coefficients its donor guard
    reads them with.

    One pass takes the whole packet.  With several each takes its share, and the guard holds the column's own outflow
    to what every share still to come leaves: judged by its own share alone, an early pass could spend what the finer
    class has already taken out of the column."""
    index, count = part
    if count == 1:
        return register, coefficients
    return register * (1.0 / count), coefficients * ((count - index) / count)


class ClassCount:
    """The largest count any block of a class needs; every block of the class calls it once per class step."""

    def __init__(self, members: int) -> None:
        self._barrier = threading.Barrier(int(members))
        self._values: list[int] = []
        self._lock = threading.Lock()
        self._largest = 1

    def __call__(self, need: int) -> int:
        with self._lock:
            self._values.append(int(need))
        if self._barrier.wait(timeout=600) == 0:
            self._largest = max(self._values)
            self._values.clear()
        self._barrier.wait(timeout=600)
        return self._largest


def class_transport(native: Any, klass: Any, *, agree: Any = None, count: Any = None, copy: Any = None) -> Any:
    """The stand-in for ``advance_scalar_transport_cuda_v841`` in one class driver's step.

    The driver calls it once per Runge-Kutta stage, after filling the stage's halo.  The first pass is those three
    calls with the pass's length and densities; the others run here after the third.  ``count(args, kwargs)`` gives
    the number of passes (the card's own count by default); ``agree`` makes it one number for a class cut over cards."""
    step: dict[str, Any] = {"count": 1, "calls": []}

    def _count(args: tuple, kwargs: dict) -> int:
        import cupy as cp
        limited = kwargs.get("config_monotonic") or kwargs.get("config_positive_definite")
        rdzw = step.get("rdzw")
        if rdzw is None:
            rdzw = step["rdzw"] = cp.asarray(kwargs["rdzw"], dtype=_fixed._count_word(cp))
        need = max(_fixed._transport_counts(
            cp, args[7], args[4], args[5], rdzw, float(klass.driver.config.config_dt), owned_cells=klass.n_owned_cells,
            horizontal=(args[0], args[6]) if limited else None))
        if agree is not None:
            need = agree(need)
        if need > 1:
            klass.scalar_steps_raised += 1
            klass.scalar_passes_most = max(klass.scalar_passes_most, need)
            if klass.scalar_steps_raised <= 3 or klass.scalar_steps_raised % 100 == 0:
                seconds = float(klass.driver.config.config_dt)
                used = min(need, _fixed.MAX_SUBSTEPS)
                print(f"hex scalar transport: rate class {klass.index} (rate {klass.rate}) moved its scalars in {used} "
                      f"passes of {seconds / used:g} s (Courant number past 1; {klass.scalar_steps_raised} class steps "
                      f"so far, most needed {klass.scalar_passes_most})", flush=True)
        return min(need, _fixed.MAX_SUBSTEPS)

    def _copy(array: Any) -> Any:
        import cupy as cp
        return cp.array(array, copy=True)

    count_of, copy_of = count or _count, copy or _copy

    def transport(*args: Any, **kwargs: Any) -> Any:
        stage = kwargs.get("rk_step")
        if (kwargs.get("config_apply_lbcs") or not kwargs.get("config_split_dynamics_transport")
                or not kwargs.get("config_scalar_advection", True) or not _fixed.enabled() or _fixed._observed()):
            return native(*args, **kwargs)
        if stage == 1:
            step["count"], step["calls"] = int(count_of(args, kwargs)), []
            klass.exchanger.scalar_pass(0, step["count"])
        total, calls = step["count"], step["calls"]
        if len(calls) != stage - 1:
            raise RuntimeError(f"rate class {klass.index}: scalar stage {stage} came without its earlier stages; its "
                               "passes would mix two steps")
        calls.append((args, kwargs))
        if total == 1:
            return native(*args, **kwargs)
        rho_old, rho_new = args[4], args[5]
        first = (*args[:4], *_fixed.density_window(0, total, rho_old, rho_new), *args[6:8], args[8] / total, *args[9:])
        result = native(*first, **kwargs)
        if stage < 3:
            return result
        for index in range(1, total):
            klass.exchanger.scalar_pass(index, total)
            start = result.scalars
            klass.exchanger.round_transport(start)
            stage_scalars = copy_of(start)
            density = _fixed.density_window(index, total, rho_old, rho_new)
            for position, (given, words) in enumerate(calls):
                if position:
                    klass.exchanger.round_transport(stage_scalars)
                result = native(*given[:2], start, stage_scalars, *density, *given[6:8], given[8] / total, *given[9:],
                                **words)
                stage_scalars = result.scalars
        step["calls"] = []
        return result

    transport.native = native
    return transport


def install(klass: Any, agree: Any = None) -> str:
    """Give the driver of one class, or of one block of it, its sub-stepping scalar step; returns what was done, in
    words."""
    driver = klass.driver
    klass.scalar_steps_raised, klass.scalar_passes_most = 0, 1
    if not _fixed.enabled():
        return f"{_fixed.ENV}=0"
    if getattr(driver, "regional_v841", None) is not None:
        return "regional route: one scalar pass per class step"
    from . import cuda_driver
    step = getattr(getattr(driver, "_step_device_v841", None), "__func__", None)
    if step is None or step.__code__ is not cuda_driver.CudaDryDycoreDriver._step_device_v841.__code__:
        return "the class driver's step is not cuda_driver's own: one scalar pass per class step"
    name = "advance_scalar_transport_cuda_v841"
    native = step.__globals__[name]
    private = {**step.__globals__, name: class_transport(getattr(native, "native", None) or native, klass, agree=agree)}
    own = types.FunctionType(step.__code__, private, step.__name__, step.__defaults__, step.__closure__)
    own.__kwdefaults__ = step.__kwdefaults__
    driver._step_device_v841 = types.MethodType(own, driver)
    return "passes as the fixed step takes them"


def receipt(classes: Sequence[Any], laws: Sequence[str]) -> list[dict[str, Any]]:
    """Per class (or block): how its scalars were stepped, and how often one pass was not enough."""
    return [{"class": int(klass.index), "rate": int(klass.rate), "law": law,
             "class_steps_with_more_than_one": int(klass.scalar_steps_raised),
             "most_needed": int(klass.scalar_passes_most)} for klass, law in zip(classes, laws)]

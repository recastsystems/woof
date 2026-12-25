"""The strongest 10 m wind since the last whole-hour frame, kept every step on both physics routes.

What it writes.  One history field, ``wind_speed_10m_max`` (m s-1): the largest 10 m wind speed of every step since the
run's last frame at a whole hour of lead, as HRRR's hourly maximum and WRF's ``WSPD10MAX`` are.  The name is
RRFS-MPAS's (MPAS-Model-rrfs Registry), so ``rw_mpas_convert`` maps it to ``WSPD10MAX`` in the frames the renderer
reads, and the strongest-wind maps (``10m_wind_1h_max``, ``10m_wind_run_max``) fold it.

THE BREAKAGE THIS PREVENTS (woof hex 0.7.13, the default MPAS suite and every ArWen-physics suite): their history
held the 10 m wind at the frame alone, so the strongest-wind map, a hurricane view's wind swath included, was a few
top-of-the-hour pictures laid over each other ("largest hourly snapshot, no stored max"), and a squall line that
crossed a place between two hours left nothing on it.

The words are the surface layer's own ``u10`` and ``v10`` after each step; no other field is read and no model word is
written.  One small kernel a step, one 2-D copy to the host a frame.  The RRFS suites compute their own
``wind_speed_10m_max`` in the diagnostics stream, which is left to them.  A fault here never stops the forecast: the
field is left out from then on, and the fault is on stderr and in the receipt.

``WOOF_HEX_WIND_MAX=off`` leaves the field out of a run on the MPAS suites (``woof hex verify-mpas`` sets it, because
it compares whole files with MPAS's own).

Partitioned executors hold one maximum for each class or rank over its own cells; the history capture places the owned
words on the global mesh, as it does every cell field.
"""

from __future__ import annotations

import os
import sys
from typing import Any, Mapping

import numpy as np

NAME = "wind_speed_10m_max"
ENV = "WOOF_HEX_WIND_MAX"
UNITS = "m s-1"
#: The words of an unfinished hour in a checkpoint.
CHECKPOINT_KEY = "wind_max:" + NAME

_SOURCE = r"""
extern "C" __global__ void hex_wind_max(
    const int n, const float* __restrict__ u, const float* __restrict__ v, float* __restrict__ most)
{
    const int c = blockDim.x * blockIdx.x + threadIdx.x;
    if (c >= n) return;
    most[c] = fmaxf(most[c], sqrtf(u[c] * u[c] + v[c] * v[c]));
}
"""


def whole_hour(lead_seconds: float) -> bool:
    """Whether a frame's lead is a whole hour (to the nearest second)."""

    return round(float(lead_seconds)) % 3600 == 0


class WindMax:
    """The running maximum on the card, folded once a step and read at each history frame."""

    def __init__(self, cp: Any, *, n_cells: int, n_out: int | None = None) -> None:
        self.cp = cp
        self.n = int(n_cells)
        self.n_out = int(n_out if n_out is not None else n_cells)
        if self.n_out < self.n:
            raise ValueError("history cell count is smaller than the computed cells")
        self.most = cp.zeros(self.n_out, dtype=cp.float32)
        self._kernel = cp.RawKernel(_SOURCE, "hex_wind_max")
        self.updates = 0
        self.frames = 0
        self.error = None

    def fail(self, where: str, error: BaseException) -> None:
        if self.error is None:
            self.error = f"{where}: {type(error).__name__}: {error}"
            print(f"wind_max: switched off for this run ({self.error}); the forecast goes on without {NAME}",
                  file=sys.stderr, flush=True)

    def _plane(self, value: Any, name: str) -> Any:
        value = value.reshape(-1)
        if int(value.size) < self.n:
            raise ValueError(f"{name} holds {int(value.size)} cells of {self.n}")
        if value.dtype != self.cp.float32:
            value = value.astype(self.cp.float32)
        return value if value.flags.c_contiguous else self.cp.ascontiguousarray(value)

    def update(self, u10: Any, v10: Any) -> None:
        """Fold this step's 10 m wind."""

        if self.error is not None:
            return
        try:
            self._kernel(((self.n + 127) // 128,), (128,),
                         (np.int32(self.n), self._plane(u10, "u10"), self._plane(v10, "v10"), self.most))
            self.updates += 1
        except Exception as error:  # noqa: BLE001 -- an output field never stops the forecast
            self.fail("update", error)

    def take(self, *, lead_seconds: float) -> dict[str, np.ndarray]:
        """The maximum on the host by name; it starts again after a frame at a whole hour of lead.

        A frame between whole hours holds the maximum so far, so whichever frames a reader keeps, the whole-hour ones
        cover every step."""

        if self.error is not None:
            return {}
        try:
            words = np.array(self.cp.asnumpy(self.most), copy=True)
            if whole_hour(lead_seconds):
                self.most.fill(0)
        except Exception as error:  # noqa: BLE001
            self.fail("take", error)
            return {}
        self.frames += 1
        return {NAME: words}

    def receipt(self) -> dict[str, Any]:
        return {"field": NAME, "updates": self.updates, "frames": self.frames, "cells": self.n,
                "window": "every step since the last frame at a whole hour of lead", "error": self.error}


def complete_start_frame(arrays: dict[str, Any]) -> bool:
    """The start frame's maximum holds that frame's own 10 m wind; True when the field was completed.

    THE BREAKAGE THIS PREVENTS (woof hex 0.7.15, every ArWen-physics suite on one card, rate classes and same-host
    ranks): the maximum is folded from the surface layer's ``u10`` and ``v10``, which hold +0 before the first physics
    call, while the start frame publishes the start file's 10 m wind (or the first call's).  Hour 0's strongest-wind
    map was calm everywhere: 0 m/s in all 59,327 cells of the Iowa 3 km region of 21 May 2024, under a 10 m wind of up
    to 19.6 m/s in the same frame.  Called after every other completion of the start frame's surface fields."""

    if NAME not in arrays or "u10" not in arrays or "v10" not in arrays:
        return False
    most = np.asarray(arrays[NAME], dtype=np.float32)
    u = np.asarray(arrays["u10"], dtype=np.float32)
    v = np.asarray(arrays["v10"], dtype=np.float32)
    if u.size != most.size or v.size != most.size:
        raise ValueError(f"start frame {NAME} has {most.size} cells and u10, v10 {u.size}, {v.size}")
    speed = np.sqrt(u * u + v * v).reshape(most.shape)
    arrays[NAME] = np.ascontiguousarray(np.maximum(most, speed), dtype=np.float32)
    return True


def checkpoint_words(wind: WindMax | None) -> dict[str, np.ndarray]:
    """The unfinished hour's words, one vector over the cells."""

    if wind is None or wind.error:
        return {}
    return {CHECKPOINT_KEY: wind.cp.asnumpy(wind.most)}


def restore_words(wind: WindMax | None, words: Mapping[str, Any]) -> None:
    """Continue a checkpoint's unfinished hour; a checkpoint written without it starts the hour at the resume."""

    if wind is None or CHECKPOINT_KEY not in words:
        return
    row = np.asarray(words[CHECKPOINT_KEY])
    # The whole extent, the same with the native dummy cell behind it, or a rank's own cells alone.
    if row.ndim != 1 or row.size not in (wind.n, wind.n_out, wind.n_out + 1) or row.dtype != np.float32:
        raise ValueError(f"checkpoint {CHECKPOINT_KEY}: {row.shape} {row.dtype} for {wind.n} cells of float32")
    row = row[:wind.n_out]
    wind.most[:row.size] = wind.cp.asarray(row)


def _new(cp: Any, *, n_cells: int, n_out: int | None = None) -> WindMax | None:
    try:
        return WindMax(cp, n_cells=n_cells, n_out=n_out)
    except Exception as error:  # noqa: BLE001 -- an output field never stops the forecast
        print(f"wind_max: not armed ({type(error).__name__}: {error}); the forecast goes on without {NAME}",
              file=sys.stderr, flush=True)
        return None


# ---------------------------------------------------------------------------------------------------------------
# the MPAS-physics routes

def attach_mpas(diagnostics: Any, output: Any, *, halo: Any = None) -> dict[str, Any]:
    """Arm the maximum on the MPAS-physics routes; returns its receipt row.

    It folds at every running-maximum update the route's output diagnostics make (once a step, and at every output
    event), on the pool's own ``u10`` and ``v10``, and is written as an extra history field.  A run whose output streams
    carry the field already (the RRFS suites' diagnostics stream) keeps the route's own."""

    if diagnostics is None or not hasattr(output, "streams"):
        return {"enabled": False, "reason": "this route has no resident output diagnostics"}
    if (os.environ.get(ENV) or "on").strip().lower() in ("off", "0", "false", "no"):
        return {"enabled": False, "reason": f"{ENV} is off"}
    for stream in output.streams.values():
        if "output" in stream.options["type"].split(";") and NAME in output.stream_fields(stream):
            return {"enabled": False, "reason": f"the run's {stream.name} stream carries {NAME}"}
    layout = diagnostics.session.layout
    held = {row["pool_name"] for row in layout.fields if row["pool"] == "diag_physics"}
    if not {"u10", "v10"} <= held:
        return {"enabled": False, "reason": "no surface layer in this run forms a 10 m wind"}
    n_solve, n_cells = int(layout.dimensions["nCellsSolve"]), int(layout.dimensions["nCells"])
    wind = _new(diagnostics.cp, n_cells=n_solve, n_out=n_cells)
    if wind is None:
        return {"enabled": False, "reason": "not armed"}
    # Whole hours are counted from the forecast's own start, which a restart keeps as initial_time.
    # THE BREAKAGE THIS PREVENTS: counted from a restart at 42 minutes, no frame was a whole hour of lead, the maximum never
    # started again, and every later hour showed the strongest wind of the run so far (up to 11.4 m/s too strong at 3 km).
    start = getattr(output, "initial_time", None) or output.current_time(step=0, dt=0)
    original = diagnostics._update_convective

    def update_convective_and_wind():
        original()
        if wind.error is None:
            try:
                wind.update(diagnostics.authority("diag_physics", "u10"), diagnostics.authority("diag_physics", "v10"))
            except Exception as error:  # noqa: BLE001
                wind.fail("pool views", error)

    diagnostics._update_convective = update_convective_and_wind
    # The per-step update runs only for an accumulating run.
    diagnostics.accumulates = True
    previous = getattr(output, "extra_history", None)
    execution = None if halo is None else halo.execution

    def extra_history():
        words = wind.take(lead_seconds=(diagnostics.when - start).total_seconds())
        if words and int(layout.dimensions["nCells"]) not in (wind.n_out, wind.n):
            # A frame whose cell count moved (a re-cut region) never gets words of another mesh.
            wind.fail("history", ValueError(f"nCells {layout.dimensions['nCells']} is not the {wind.n_out} held"))
            words = {}
        fields = {name: (array, ("nCells",), UNITS) for name, array in words.items()}
        if execution is not None:
            # Rank 0 writes the global frame: every rank's owned words, gathered (a collective at every frame).
            from .hailcast import gather_to_rank0
            fields = gather_to_rank0(execution.comm, execution.rank, execution.partition.cell_l2g, wind.n,
                                     int(execution.global_layout.dimensions["nCells"]), fields)
        return {**(previous() if previous else {}), **fields}

    output.extra_history = extra_history
    diagnostics.wind_max = wind
    return {"enabled": True, **wind.receipt()}


# ---------------------------------------------------------------------------------------------------------------
# the ArWen-physics routes: one card, rate classes and same-host ranks

def for_arwen(cp: Any, *, n_cells: int, n_out: int | None = None) -> WindMax | None:
    """The maximum on the ArWen-physics route over one mesh or partition."""

    return _new(cp, n_cells=int(n_cells), n_out=n_out)


def update_from_backend(wind: WindMax | None, backend: Any) -> None:
    """Fold the committed step's 10 m wind from the engine driver's own fields (the words history publishes)."""

    if wind is None or wind.error is not None:
        return
    try:
        fields = backend._seam._driver.fields
        u10, v10 = fields["u10"], fields["v10"]
    except (AttributeError, KeyError, TypeError) as error:
        wind.fail("the engine driver's u10 and v10", error)
        return
    wind.update(u10, v10)


def attach_rank(stack: dict[str, Any], cp: Any, *, initial: bool, physics: Any = None) -> None:
    """Arm one partition (a rate class or a same-host rank); ``initial``: fold the start state, as one card does.

    A selection without a surface layer (``physics``; woof.hex.physics_suites.fields_no_scheme_computes) arms none, as
    one card does: its 10 m wind is the engine's allocated zero."""

    from woof.hex.physics_suites import fields_no_scheme_computes
    if "u10" in fields_no_scheme_computes(physics):
        stack["wind_max"] = None
        return
    cells = int(stack["driver"].horizontal.ncells)
    stack["wind_max"] = for_arwen(cp, n_cells=cells)
    if initial:
        rank_update(stack)


def rank_update(stack: Mapping[str, Any]) -> None:
    """Fold this partition's committed step (call after its step, inside its device scope)."""

    update_from_backend(stack.get("wind_max"), stack["backend"])


def rank_history_arrays(stack: Mapping[str, Any], *, lead_seconds: float) -> dict[str, np.ndarray]:
    """This partition's maximum for its history capture.

    Every rank's capture must carry the same fields, so a partition whose maximum switched off after a fault hands
    zeros; the fault is on stderr."""

    wind = stack.get("wind_max")
    if wind is None:
        return {}
    return wind.take(lead_seconds=lead_seconds) or {NAME: np.zeros(wind.n_out, dtype=np.float32)}

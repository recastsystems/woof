# SPDX-License-Identifier: Apache-2.0
"""The derivative pool of the gfs_v17 step: one binary64 array per active CCPP standard name.

A derivative pool ``d`` holds BASE names only; a slice name (``specific_humidity`` = row 0 of
``tracer_concentration``, ``surface_air_pressure`` = row 0 of ``air_pressure_at_interface``, ...) is a view of its
base, exactly as :func:`woof.core.gfs_v17_bind.get` resolves it in the forward pool, so a write through one name
is seen through the other in the derivative as in the forward.  Missing entries are zeros of the forward's shape
(``shapes``, read from the forward pool when the trajectory is recorded).
"""
from __future__ import annotations

import os

from woof.core import gfs_v17_bind as B


def default_ad_dtype():
    import cupy as cp
    return cp.float32 if (os.environ.get('WOOF_GFS_V17_AD_F32', '0').strip().lower() in ('1', 'true', 'yes', 'on') or os.environ.get('WOOF_GFS_V17_ANALYTICAL_AD', '0').strip().lower() in ('1', 'true', 'yes', 'on')) else cp.float64


class HostDraws:
    """Random directions for the derivative checks: NumPy's generator, handed over as arrays of ``cp``.

    Drawn on the host because cupy's generator needs cuRAND, which the GPU extras leave out; a seed gives the same
    directions on every card."""

    def __init__(self, cp, seed: int):
        import numpy as np
        self._cp, self._rng = cp, np.random.default_rng(seed)

    def standard_normal(self, shape):
        return self._cp.asarray(self._rng.standard_normal(shape))

    def uniform(self, low, high, size):
        return self._cp.asarray(self._rng.uniform(low, high, size))


def base_of(std: str):
    """(base name, row or tracer index or None) of a standard name in the GFS pool."""
    if std in B._SLICES:
        return B._SLICES[std]
    if std in B._TRACER_SLICES:
        return B._TRACER_SLICES[std]
    return std, None


DEFAULT_F64_FIELDS: frozenset[str] = frozenset((
    "sea_ice_area_fraction_of_sea_area_fraction",
    "surface_skin_temperature",
))


class DerivPool(dict):
    """A derivative pool: ``dp(std)`` returns the (created on first use) derivative array of ``std``."""

    def __init__(self, shapes: dict, *args, dtype=None, f64_fields=None, **kw):
        super().__init__(*args, **kw)
        self.shapes = dict(shapes)
        self.own = frozenset(self.shapes.pop(OWN, ()))
        self.dtype = default_ad_dtype() if dtype is None else dtype
        self.f64_fields = DEFAULT_F64_FIELDS if f64_fields is None else frozenset(f64_fields)

    def __call__(self, std: str):
        import cupy as cp
        base, row = (std, None) if std in self.own else base_of(std)
        if base not in self:
            if base not in self.shapes:
                raise KeyError(f"the derivative pool has no shape for {base} (not in the recorded forward pool)")
            dt = cp.float64 if base in self.f64_fields else self.dtype
            self[base] = cp.zeros(self.shapes[base], dtype=dt)
        a = self[base]
        return a if row is None else a[row]

    def _layout(self) -> dict:
        return {**self.shapes, OWN: self.own}

    def zeros_like(self) -> "DerivPool":
        return DerivPool(self._layout(), dtype=self.dtype, f64_fields=self.f64_fields)

    def copy(self) -> "DerivPool":
        return DerivPool(
            self._layout(),
            {k: v.copy() for k, v in self.items()},
            dtype=self.dtype,
            f64_fields=self.f64_fields,
        )


#: Key of a layout (pool_shapes) holding the slice names that are arrays of their own in the forward pool.
OWN = "__own__"


def pool_shapes(f: dict) -> dict:
    """The derivative's layout from a forward pool: the shape of every array, and under :data:`OWN` the slice names
    the pool holds as arrays of their OWN (a host that stores surface_air_pressure apart from the interface pressures:
    gfs_v17_bind.get then reads that array, so the derivative must too).  A slice name the pool holds as a view of its
    base (the SAMF binding stores specific_humidity as tracer_concentration[0]) stays a view in the derivative."""
    out = {}
    own = set()
    for k, v in f.items():
        if hasattr(v, "shape") and getattr(v, "ndim", 0) > 0:
            out[k] = tuple(v.shape)
            if k in B._SLICES or k in B._TRACER_SLICES:
                base, row = base_of(k)
                b = f.get(base)
                if b is None or not hasattr(b, "data") or b[row].data.ptr != v.data.ptr:
                    own.add(k)
    out[OWN] = frozenset(own)
    return out


def snapshot(f: dict, names) -> dict:
    """A recorded copy of ``names`` from forward pool ``f`` (slice names resolved), plus every host scalar."""
    snap = {k: v for k, v in f.items() if not hasattr(v, "shape") or getattr(v, "ndim", 1) == 0}
    for n in names:
        a = B.get(f, n)
        if a is not None:
            snap[n] = recorded_copy(a)
    return snap


def recorded_copy(a):
    """``a`` as a trajectory holds it: an array of its own, in binary32 when WOOF_GFS_V17_AD_F32 asks for it."""
    import cupy as cp
    if (os.environ.get('WOOF_GFS_V17_AD_F32', '0').strip() in ('1', 'true', 'True')
            and getattr(a, 'dtype', None) == cp.float64):
        return cp.array(a, dtype=cp.float32, copy=True)
    return cp.array(a, copy=True)


def record_slot(binding, twin, state, ctx):
    """Run the slot's bound forward once and return what ``twin`` differentiates it from (None without a twin).

    Every place that records a slot for its twin goes through here: the pool fields the twin reads, copied before the
    call, or, for a twin with a ``record_forward`` of its own, the inputs its forward launched with, including the ones
    the binding holds outside the pool.  THE BREAKAGE THIS PREVENTS: the drag twin took its settings from the pool's
    own cell area and the defaults, so drag physics switched off by an override was still differentiated, and with the
    whole mesh's cell areas registered the forward ran the C768 row and the twin C192; and it took its time step from
    the pool's ``timestep_for_physics`` where the forward launches with the step context's, so a step of 20 s recorded
    over a pool that says 10 s was differentiated at 10 s."""
    record = getattr(twin, "record_forward", None)
    if record is not None:
        return record(binding, state, ctx)
    snap = None if twin is None else snapshot(state.fields, twin.reads)
    binding(state, ctx)
    return snap


def dot(a: DerivPool, b: DerivPool, names=None) -> float:
    """Sum over the shared (or named) base arrays of a * b, binary64."""
    import cupy as cp
    keys = names if names is not None else sorted(set(a) & set(b))
    s = 0.0
    for k in keys:
        if k in a and k in b:
            s += float(cp.sum(a[k].astype(cp.float64) * b[k].astype(cp.float64)))
    return s

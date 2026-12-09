"""The hex engine behind the bridge's interface: the hook slot for the forward, the hexad C ABI for the reverse.

  forward   the window's forecast in THIS process with the slot's callback installed
            (woof.hex.ad.external_tendency.install): the bridge's callback writes each step's tendency, and the
            adapter copies it on the card into slice k of a table (nsteps, nz, ncol) per field (no host round trip).
  reverse   a hexad session (woof.hex.ad.torch_reverse.Reverse) over a plan recorded with a table in the slot, whose
            table words are the ones this forward wrote: the session replays the forward with them, and after the
            reverse passes step k, slice k of the table allocation's shadow is step k's slot cotangent (contract (b)),
            read in place.  Cotangents into the state at boundary k go in by Reverse.put (the session's named fields:
            theta, rho, u, w, species) or, for a field the session does not name (pressure, the cell winds, surface
            fields), by an add into its plan allocation's shadow (state_allocs).
            A state_allocs entry may be a callback of the zero-based boundary number
            returning a ShadowSpan. Use this when the forecast recycles packed buffers.

Two pieces are the caller's, because they belong to the door and the runner, not the bridge:
  forecast(window) -> {name: array}   runs the window's forecast in this process and returns the named state at its
                                      end (the arrays the loss reads)
  open_session(window, tables) -> (reverse, table_allocs)
                                      a Reverse whose trajectory is bound with the given tables as the slot's
                                      boundary-0 words, and the plan allocation id or ShadowSpan of each field's table
"""
from __future__ import annotations

from dataclasses import dataclass
from math import prod

import numpy as np

from .engine import SLOT_FIELDS

#: The increment names a hexad session takes in put/init (hexad_phys.h, hexad_field).
SESSION_FIELDS = ("theta", "rho", "u", "w", "qv", "qc", "qr", "qi", "qs", "qg", "nifa", "nwfa")


@dataclass(frozen=True)
class ShadowSpan:
    """A contiguous field in a recorded allocation, optionally padded along its last axis.

    offset is in bytes. shape is the stored shape of a state field or of one time slice
    of a tendency table. The active columns start at column zero in each stored row.
    """
    allocation: int
    offset: int = 0
    shape: tuple[int, ...] | None = None


class HexEngine:
    def __init__(self, forecast, open_session, *, ncol, nz, xp=None, dtype=np.float32, slot_fields=SLOT_FIELDS,
                 neighbours=None, state_allocs=None, install=None, uninstall=None,
                 snapshot_fn=None, restore_fn=None, state_grad_fields=None, release_session=None):
        if xp is None:
            import cupy as xp
        if install is None or uninstall is None:
            from woof.hex.ad import external_tendency as et
            install, uninstall = et.install, et.uninstall
        self.forecast, self.open_session = forecast, open_session
        self.install, self.uninstall = install, uninstall
        self.xp, self.dtype = xp, dtype
        self.ncol, self.nz = int(ncol), int(nz)
        self.slot_fields = tuple(slot_fields)
        self._neighbours = neighbours
        self.state_allocs = dict(state_allocs or {})
        self.itemsize = np.dtype(dtype).itemsize
        self.times = {}
        self.rev = None
        self._end = None
        self._snapshot_fn = snapshot_fn
        self._restore_fn = restore_fn
        self._state_grad_fields = tuple(state_grad_fields) if state_grad_fields is not None else None
        self._release_session = release_session
        self._last_state_grad = None
        self._last_state_shapes = {}

    def neighbours(self):
        if self._neighbours is None:
            raise ValueError("this HexEngine was given no neighbour table (the mesh's cellsOnCell, zero-based)")
        return self._neighbours

    # ---- forward ----------------------------------------------------------------------------------------------
    def run_forward(self, window, callback, record=True):
        n, xp = int(window.length), self.xp
        tables = {f: xp.zeros((n, self.nz, self.ncol), self.dtype) for f in self.slot_fields}

        def slot(k, state):
            out = callback(k, state) if callback is not None else None
            if not out:
                return None
            for f, a in out.items():
                if a is not None:
                    tables[f][k] = a          # on the card: the table the recording's slot replays
            return out

        self.install(slot, fields=self.slot_fields)
        try:
            self._end = self.forecast(window)
        finally:
            self.uninstall()
        if isinstance(self._end, dict):
            for name, arr in self._end.items():
                if hasattr(arr, "shape"):
                    self._last_state_shapes[name] = tuple(arr.shape)
        self.n, self.tables, self.rev = n, tables, None
        self._last_state_grad = None
        if record:
            self.rev, self.table_allocs = self.open_session(window, tables)
            self._k = None

    def state(self):
        return self._end

    # ---- reverse ----------------------------------------------------------------------------------------------
    def _split(self, g_add):
        put, shadow = {}, {}
        for name, g in (g_add or {}).items():
            if name in SESSION_FIELDS:
                put[name] = g
            elif name in self.state_allocs:
                shadow[name] = g
            else:
                raise ValueError(f"no way to add a cotangent into state field {name!r}: the session names "
                                 f"{SESSION_FIELDS} and no plan allocation was given for it (state_allocs)")
        return put, shadow

    def _shadow_add(self, shadow):
        for name, g in shadow.items():
            span = self.state_allocs[name]
            if callable(span):
                span = span(self._k)
            view = self._field_view(span, g.shape)
            view += g.astype(view.dtype, copy=False)

    def _field_view(self, span, shape, step=0):
        if not isinstance(span, ShadowSpan):
            span = ShadowSpan(span)
        shape = tuple(shape)
        stored = tuple(span.shape) if span.shape is not None else shape
        if (span.offset < 0 or span.offset % self.itemsize or
                stored[:-1] != shape[:-1] or len(stored) != len(shape) or
                (shape and stored[-1] < shape[-1])):
            raise ValueError(f"invalid shadow span {span} for shape {shape}")
        nbytes = prod(stored) * self.itemsize
        view = self.rev.shadow(span.allocation, span.offset + step * nbytes, nbytes)
        if view.nbytes != nbytes:
            raise ValueError(f"short shadow span {span}: needed {nbytes} bytes, got {view.nbytes}")
        view = view.reshape(stored)
        return view[..., :shape[-1]] if stored != shape else view

    def reverse_step(self, g_add=None):
        put, shadow = self._split(g_add)
        if self._k is None:
            self.rev.init(put or None)
            self._k = self.n
        elif put:
            self.rev.put(put)
        self._shadow_add(shadow)
        self.rev.step()
        self._k -= 1
        return self._slot(self._k)

    def _capture_step0_grad(self):
        if self.rev is None:
            return None
        fields = self._state_grad_fields
        if fields is None:
            return None
        out = {}
        session_req = {}
        for name in fields:
            shape = self._last_state_shapes.get(name, (self.nz, self.ncol))
            if name in SESSION_FIELDS and hasattr(self.rev, "get"):
                session_req[name] = self.xp.zeros(shape, dtype=self.dtype)
            elif name in self.state_allocs:
                span = self.state_allocs[name]
                if callable(span):
                    span = span(0)
                out[name] = self._field_view(span, shape).copy()
        if session_req:
            self.rev.get(session_req)
            for name, arr in session_req.items():
                out[name] = arr[..., :self.ncol].copy()
        return out or None

    def reverse_end(self, g_add=None):
        put, shadow = self._split(g_add)
        if put:
            self.rev.put(put)
        self._shadow_add(shadow)
        if hasattr(self.rev, "reverse_end"):
            res = self.rev.reverse_end()
            self._last_state_grad = res if isinstance(res, dict) else self._capture_step0_grad()
        else:
            self._last_state_grad = self._capture_step0_grad()
        self._k = None
        return self._last_state_grad

    def snapshot_state(self, device="cpu"):
        """Snapshot the engine's current prognostic state for segmented checkpointing."""
        if self._snapshot_fn is not None:
            return self._snapshot_fn(device=device)
        if not isinstance(self._end, dict):
            return None
        out = {}
        for name, arr in self._end.items():
            if not hasattr(arr, "shape"):
                continue
            if device == "cpu" and self.xp is not np and hasattr(arr, "get"):
                out[name] = arr.get().copy()
            else:
                out[name] = arr.copy()
        return out

    def restore_state(self, snapshot):
        """Restore a previously checkpointed state before the next segment's run_forward."""
        if self._restore_fn is not None:
            self._restore_fn(snapshot)
        elif snapshot is not None:
            raise RuntimeError("HexEngine.restore_state requires a restore_fn callback for segmented checkpointing")

    def step0_state_grad(self):
        """Boundary-0 state cotangent captured at reverse_end."""
        return self._last_state_grad

    def release_tape(self):
        """Release the active reverse session and tendency tables immediately after segment backward."""
        if self.rev is not None and self._release_session is not None:
            self._release_session(self.rev)
        self.rev = None
        self.tables = None

    def reverse_window(self, g_by_boundary):
        out = [None] * self.n
        for k in range(self.n - 1, -1, -1):
            out[k] = self.reverse_step(g_by_boundary.get(k + 1))
        self.reverse_end(g_by_boundary.get(0))
        return out

    def _slot(self, k):
        return {f: self._field_view(self.table_allocs[f], (self.nz, self.ncol), step=k)
                for f in self.slot_fields}

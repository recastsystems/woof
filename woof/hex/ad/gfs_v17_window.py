# SPDX-License-Identifier: Apache-2.0
"""A window of coupled gfs_v17 steps for the derivative doors: checkpointed, column-chunked, priced.

:class:`woof.hex.ad.gfs_v17_coupled.CoupledGfsV17Adjoint` keeps every step's physics trajectory on the card, and its
physics runs every column of the mesh at once: one 60 km step's trajectory alone does not fit a 32 GB card.  This
module runs the same coupled step (the same :class:`~woof.hex.ad.gfs_v17_coupled.StepPhysicsOperator`, the same
dynamics) in two ways that change no number of it:

* **checkpointed**: the forward keeps, for each step, only the step's inputs on the host (the dycore state, the
  column state handed to the physics, the GFS pool fields carried between steps); the tangent and the adjoint
  re-record step ``k`` from them, so one step's trajectory is on the card at a time.  The re-recorded step is the
  same forward (same inputs, same code), so the tangent and the adjoint are of the recorded window.
* **column-chunked**: the physics runs ``chunk_cols`` columns at a time (every scheme of the step is a column
  scheme); the dynamics runs the whole mesh.  The tendencies of the chunks are put together before the dynamics.
  The step after the microphysics (the host's GFS_MP_generic_post and maximum_hourly_diagnostics, after TEMPO) runs
  chunk by chunk on the carried pool, with the atmosphere fields phase one left, kept on the host until then; its
  record is checkpointed with the step, so its tangent and adjoint replay nothing.

THE BREAKAGE THIS PREVENTS: the doors refused gfs_v17 because no door ran the coupled step; a door that runs it as
it stands holds every step's tape and every column's pool on the card, and a 60 km window of a few steps then needs
far more than a 32 GB card.
"""
from __future__ import annotations

import dataclasses
from functools import lru_cache
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from . import gfs_v17_coupled as C
from . import tempo_sweep
from . import window_rules as WR

#: Independent seed gradients sharing one on-card step tape during a window reverse.
AD_TAPE_BATCH = 4

#: GFS pool fields made fresh from the column state at every step (the hand-over), never carried between steps.
ATMOSPHERE_FIELDS = frozenset((
    "physics_timestep_initial_air_temperature", "air_temperature",
    "physics_timestep_initial_x_wind", "x_wind",
    "physics_timestep_initial_y_wind", "y_wind",
    "air_pressure", "air_pressure_at_interface", "surface_air_pressure",
    "air_pressure_difference_between_midlayers",
    "dimensionless_exner_function", "dimensionless_exner_function_at_interface",
    "height_above_mean_sea_level", "geopotential_at_interface", "geopotential",
    "_mpas_exner", "physics_timestep_initial_tracer_concentration", "tracer_concentration",
    "physics_timestep_initial_specific_humidity", "specific_humidity",
))

#: Process-split accumulators zeroed unconditionally by from_column_state at the start of every step
#: (and never read by after_microphysics); omitting them from step checkpoints saves ~0.873 GiB/step at 60 km.
import threading as _threading


def _temperature_reverse(prepared, g_temperature):
    """(gradient of theta, gradient of exner) for a temperature gradient: the rule generated from the host's
    temperature kernel (window_rules), the one reverse of T = theta * exner in this window. The single-seed reverse
    and the multi-seed seeds both take it.

    THE BREAKAGE THIS PREVENTS: the multi-seed seeds of the per-species transpose pairs (276de7bd) kept a hand chain
    rule for T = theta * exner while every other reverse took the generated one, so the two reverses of one window
    could round differently, and tests/test_ad_window_rules.py::test_no_hand_rule_is_left_in_the_window failed
    under gpuwm 3.0.13."""
    import cupy as cp
    return WR.host_temperature_adjoint(prepared.th_p, prepared.pi_p, cp.asarray(g_temperature))

#: what the radii's twin keeps on the card between calls: its tape, and the areas it works in
RADII_BUFFERS = ("_slab_tag", "_slab_b", "_slab_p", "_work", "_states", "_scratch_av", "_scratch_dd_h", "_scratch_dd_l",
                 "_live_buf", "_remap_buf")
_RADII_LOCKS: dict[int, _threading.RLock] = {}
_RADII_LOCKS_GUARD = _threading.Lock()


def _radii_lock(dev_id: int):
    try:
        from woof.ad.tempo_gfs.runtime import device_lock as _tempo_device_lock
        return _tempo_device_lock(dev_id)
    except Exception:
        pass
    with _RADII_LOCKS_GUARD:
        lk = _RADII_LOCKS.get(dev_id)
        if lk is None:
            lk = _threading.RLock()
            _RADII_LOCKS[dev_id] = lk
        return lk


def _detach_views_gpu(pool: Mapping[str, Any]) -> dict:
    """Ensure EVERY GPU-resident pool array owns a unique independent buffer (breaking BOTH sliced views
    AND multi-key references to the same owning array so resident forward == host replay 100% identically!)."""
    cp = _cp()
    out: dict[str, Any] = {}
    seen_ptrs: set[int] = set()
    for k, v in pool.items():
        if isinstance(v, cp.ndarray):
            ptr = int(v.data.ptr) if hasattr(getattr(v, "data", None), "ptr") else (int(v.__array_interface__["data"][0]) if hasattr(v, "__array_interface__") else id(v))
            if v.base is not None or not v.flags.c_contiguous or ptr in seen_ptrs:
                c = v.copy()
                out[k] = c
                seen_ptrs.add(int(c.data.ptr) if hasattr(getattr(c, "data", None), "ptr") else (int(c.__array_interface__["data"][0]) if hasattr(c, "__array_interface__") else id(c)))
            else:
                out[k] = v
                seen_ptrs.add(ptr)
        else:
            out[k] = v
    return out

_CHECKPOINT_OMIT = frozenset((
    "process_split_cumulative_tendency_of_air_temperature",
    "process_split_cumulative_tendency_of_x_wind",
    "process_split_cumulative_tendency_of_y_wind",
    "process_split_cumulative_tendency_of_tracers",
))


class WindowError(RuntimeError):
    """A gfs_v17 window cannot be run as asked, with the reason named."""


def _cp():
    import cupy as cp
    return cp


def column_chunks(ncol: int, chunk_cols: int) -> list[slice]:
    """The column slices the physics runs: all columns at once when ``chunk_cols`` is 0 or not smaller."""
    step = int(chunk_cols) if chunk_cols and int(chunk_cols) < ncol else ncol
    return [slice(c0, min(ncol, c0 + step)) for c0 in range(0, ncol, step)]


def _fast_ckpt_enabled() -> bool:
    """Opt-in fast checkpointing & pinned staging under WOOF_GFS_V17_ANALYTICAL_AD=1 (0 numerical diff)."""
    import os
    if os.environ.get("WOOF_GFS_V17_ANALYTICAL_AD", "").strip().lower() not in ("1", "true", "yes", "on"):
        return False
    return os.environ.get("WOOF_GFS_V17_FAST_CKPT", "1").strip().lower() not in ("0", "false", "no", "off")


def _large_card() -> bool:
    """True on >= 60 GiB cards with >= 24 GiB currently free unless disabled."""
    import os
    if os.environ.get("WOOF_GFS_V17_KEEP_AD_GPU", "1").strip().lower() in ("0", "false", "no", "off"):
        return False
    cp = _cp()
    try:
        free, total = cp.cuda.Device().mem_info
        return int(total) >= 60 * 1024**3 and int(free) >= 24 * 1024**3
    except Exception:
        return False


class _PinnedStager:
    """Fixed-capacity (256 MiB) pinned host staging buffer operating strictly on the caller's
    current CUDA stream (100% race-free with null and nonblocking streams; per-(device, thread) isolated)."""

    def __init__(self, cap_bytes: int = 256 * 1024 * 1024) -> None:
        self.cap_bytes = int(cap_bytes)
        self._mem = None
        self._buf = None

    def _ensure(self):
        cp = _cp()
        if self._mem is None or self._buf is None:
            self._mem = cp.cuda.alloc_pinned_memory(self.cap_bytes)
            self._buf = np.frombuffer(self._mem, dtype=np.uint8, count=self.cap_bytes)
        return self._buf, cp.cuda.get_current_stream()

    def to_host_dict(self, fields: Mapping[str, Any]) -> dict:
        cp = _cp()
        out: dict[str, Any] = {}
        pending: list[tuple[str, Any]] = []
        for k, v in fields.items():
            if isinstance(v, cp.ndarray):
                if v.size == 0:
                    out[k] = np.empty(v.shape, dtype=v.dtype)
                elif v.nbytes > self.cap_bytes:
                    out[k] = cp.asnumpy(v)
                else:
                    vc = v if v.flags.c_contiguous else cp.ascontiguousarray(v)
                    pending.append((k, vc))
            else:
                out[k] = v
        if not pending:
            return out
        buf, stream = self._ensure()
        i = 0
        n = len(pending)
        while i < n:
            off = 0
            batch: list[tuple[str, np.ndarray]] = []
            while i < n:
                k, vc = pending[i]
                nb = int(vc.nbytes)
                align_off = (off + 63) & ~63
                if align_off + nb > buf.nbytes and batch:
                    break
                if align_off + nb > buf.nbytes:
                    out[k] = cp.asnumpy(vc)
                    i += 1
                    continue
                pin_view = buf[align_off:align_off + nb].view(vc.dtype).reshape(vc.shape)
                vc.get(stream=stream, out=pin_view, blocking=False)
                batch.append((k, pin_view))
                off = align_off + nb
                i += 1
            if batch:
                stream.synchronize()
                for k, pv in batch:
                    dst = np.empty(pv.shape, dtype=pv.dtype)
                    np.copyto(dst, pv)
                    out[k] = dst
        return out

    def to_card_dict(self, fields: Mapping[str, Any], *, into: Mapping[str, Any] | None = None) -> dict:
        """Stage host arrays to device on the caller's current CUDA stream (100% race-free).
        If ``into`` supplies pre-existing device arrays with matching shape & dtype, stages directly
        into them without extra device allocation or D2D copy."""
        cp = _cp()
        out: dict[str, Any] = {}
        pending: list[tuple[str, np.ndarray, Any]] = []
        for k, v in fields.items():
            if isinstance(v, np.ndarray):
                tgt = into.get(k) if into is not None else None
                if not (isinstance(tgt, cp.ndarray) and tgt.shape == v.shape and tgt.dtype == v.dtype and tgt.flags.c_contiguous):
                    tgt = None
                if v.size == 0:
                    out[k] = tgt if tgt is not None else cp.empty(v.shape, dtype=v.dtype)
                elif v.nbytes > self.cap_bytes:
                    arr = cp.asarray(v)
                    if tgt is not None:
                        tgt[...] = arr
                        out[k] = tgt
                    else:
                        out[k] = arr
                else:
                    vc = v if v.flags.c_contiguous else np.ascontiguousarray(v)
                    pending.append((k, vc, tgt))
            else:
                out[k] = v
        if not pending:
            return out
        buf, stream = self._ensure()
        i = 0
        n = len(pending)
        while i < n:
            off = 0
            batch: list[tuple[str, Any]] = []
            while i < n:
                k, vc, tgt = pending[i]
                nb = int(vc.nbytes)
                align_off = (off + 63) & ~63
                if align_off + nb > buf.nbytes and batch:
                    break
                if align_off + nb > buf.nbytes:
                    arr = cp.asarray(vc)
                    if tgt is not None:
                        tgt[...] = arr
                        out[k] = tgt
                    else:
                        out[k] = arr
                    i += 1
                    continue
                pin_view = buf[align_off:align_off + nb].view(vc.dtype).reshape(vc.shape)
                np.copyto(pin_view, vc)
                dst = tgt if tgt is not None else cp.empty(vc.shape, dtype=vc.dtype)
                dst.set(pin_view, stream=stream)
                batch.append((k, dst))
                off = align_off + nb
                i += 1
            if batch:
                stream.synchronize()
                for k, dst in batch:
                    out[k] = dst
        return out


_STAGERS: dict[tuple[int, int], _PinnedStager] = {}


def _stager() -> _PinnedStager:
    import threading
    cp = _cp()
    key = (int(cp.cuda.Device().id), threading.get_ident())
    st = _STAGERS.get(key)
    if st is None:
        st = _PinnedStager()
        _STAGERS[key] = st
    return st


def _slice_host_cols(fields: Mapping[str, Any], ncol: int, sl: slice) -> dict:
    """Slice host arrays along their column axis BEFORE H2D upload (C-times less PCIe in chunked replay)."""
    full = (sl.start in (None, 0) and sl.stop == ncol and sl.step in (None, 1))
    if full:
        return dict(fields)
    out: dict[str, Any] = {}
    for k, v in fields.items():
        if isinstance(v, np.ndarray) and v.ndim > 0 and v.shape[-1] == ncol:
            sub = v[..., sl]
            out[k] = sub if sub.flags.c_contiguous else np.ascontiguousarray(sub)
        else:
            out[k] = v
    return out


def _cols_of(value, ncol: int, sl: slice):
    """``value``'s columns ``sl`` (its last axis is the column axis when it has ``ncol`` entries)."""
    cp = _cp()
    if hasattr(value, "shape") and getattr(value, "ndim", 0) > 0 and value.shape[-1] == ncol:
        full = (sl.start in (None, 0) and sl.stop == ncol and sl.step in (None, 1))
        if isinstance(value, np.ndarray):   # a host array: only the chunk goes to the card
            sub = value if full else value[..., sl]
            return cp.asarray(sub if sub.flags.c_contiguous else np.ascontiguousarray(sub))
        arr = cp.asarray(value)
        if full:
            # Copy even on single-chunk so 1-chunk ownership/aliasing matches multi-chunk 100% identically!
            return cp.array(arr, copy=True, order="C")
        return cp.ascontiguousarray(arr[..., sl])
    return value


def _to_host(fields: Mapping[str, Any]) -> dict:
    if _fast_ckpt_enabled():
        return _stager().to_host_dict(fields)
    cp = _cp()
    return {k: (cp.asnumpy(v) if isinstance(v, cp.ndarray) else v) for k, v in fields.items()}


def _to_card(fields: Mapping[str, Any]) -> dict:
    if _fast_ckpt_enabled():
        return _stager().to_card_dict(fields)
    cp = _cp()
    return {k: (cp.asarray(v) if isinstance(v, np.ndarray) else v) for k, v in fields.items()}


def _tree_to_host(tree):
    """A nested dict of card arrays (a twin's record) moved to the host."""
    cp = _cp()
    if isinstance(tree, Mapping):
        if _fast_ckpt_enabled():
            flat = {k: v for k, v in tree.items() if isinstance(v, cp.ndarray)}
            host_flat = _stager().to_host_dict(flat) if flat else {}
            return {k: (host_flat[k] if k in host_flat else _tree_to_host(v)) for k, v in tree.items()}
        return {k: _tree_to_host(v) for k, v in tree.items()}
    return cp.asnumpy(tree) if isinstance(tree, cp.ndarray) else tree


def _tree_to_card(tree):
    cp = _cp()
    if isinstance(tree, Mapping):
        if _fast_ckpt_enabled():
            flat = {k: v for k, v in tree.items() if isinstance(v, np.ndarray)}
            card_flat = _stager().to_card_dict(flat) if flat else {}
            return {k: (card_flat[k] if k in card_flat else _tree_to_card(v)) for k, v in tree.items()}
        return {k: _tree_to_card(v) for k, v in tree.items()}
    return cp.asarray(tree) if isinstance(tree, np.ndarray) else tree


def _pool_to_host(pool, *, keep_on_gpu: bool = False):
    """A derivative pool (woof.ad.gfs_v17.pool.DerivPool) moved to the host between steps:
    ``(layout, arrays, dtype_name, f64_fields)`` so lazy allocations after restoration preserve
    the exact pool dtype and promoted FP64 high-cancellation field set."""
    if pool is None:
        return None
    if keep_on_gpu:
        return pool
    dt = getattr(pool, "dtype", None)
    dt_name = np.dtype(dt).name if dt is not None else None
    f64_fields = tuple(sorted(getattr(pool, "f64_fields", ())))
    return pool._layout(), _to_host(dict(pool)), dt_name, f64_fields


def _pool_to_card(saved):
    if saved is None:
        return None
    from woof.ad.gfs_v17.pool import DerivPool
    if isinstance(saved, DerivPool):
        return saved
    if len(saved) == 4:
        layout, arrays, dt_name, f64_fields = saved
        cp = _cp()
        dtype = getattr(cp, dt_name) if dt_name is not None else None
        return DerivPool(layout, _to_card(arrays), dtype=dtype, f64_fields=f64_fields)
    layout, arrays = saved
    return DerivPool(layout, _to_card(arrays))


def _diff_pool_against_base_gpu(pool: Mapping[str, Any], base_gpu: Mapping[str, Any],
                                first_host: Mapping[str, Any]) -> dict:
    """Compare a step's GPU pool against step-0's GPU baseline with a SINGLE device sync,
    sharing step-0's host arrays for every bitwise-identical static field and transferring
    ONLY mutated fields over PCIe (handles 0-D scalars, empty arrays, and all dtypes safely)."""
    cp = _cp()
    out: dict[str, Any] = {}
    cands: list[str] = []
    changed: dict[str, Any] = {}
    for name, val in pool.items():
        if not isinstance(val, cp.ndarray):
            out[name] = val
            continue
        base = base_gpu.get(name)
        hbase = first_host.get(name)
        if (isinstance(base, cp.ndarray) and isinstance(hbase, np.ndarray)
                and val.shape == base.shape and val.dtype == base.dtype):
            if val is base or val.size == 0:
                out[name] = hbase
            else:
                cands.append(name)
        else:
            changed[name] = val
    if cands:
        flags = cp.empty(len(cands), dtype=cp.bool_)
        for idx, name in enumerate(cands):
            v = pool[name]
            b = base_gpu[name]
            vc = v if v.flags.c_contiguous else cp.ascontiguousarray(v)
            bc = b if b.flags.c_contiguous else cp.ascontiguousarray(b)
            cp.all(vc.ravel().view(cp.uint8) == bc.ravel().view(cp.uint8), out=flags[idx:idx + 1].reshape(()))
        same = flags.get()
        for idx, name in enumerate(cands):
            if same[idx]:
                out[name] = first_host[name]
            else:
                changed[name] = pool[name]
    if changed:
        out.update(_to_host(changed))
    return out


def _fast_snapshot_dycore_state(dycore) -> dict[str, np.ndarray]:
    """Exact match to compiled.engine.snapshot_dycore_state using pinned staging without redundant .copy()."""
    from .compiled import engine as E
    st = dycore.atmosphere.state
    sv = dycore.atmosphere.saved
    dev = {}
    for k in ("rho", "rho_theta", "rho_u", "rho_w", "scalars"):
        dev[k] = getattr(st, k)
    for k in E.SAVED_KEYS:
        dev[f"saved.{k}"] = getattr(sv, k)
    out = _to_host(dev)
    for k, v in out.items():
        if isinstance(v, np.ndarray) and not isinstance(dev[k], _cp().ndarray):
            out[k] = v.copy()
    out["_time_seconds"] = np.array([float(st.time_seconds)], dtype=np.float64)
    return out


def _fast_restore_dycore_state(dycore, snap: Mapping[str, np.ndarray], *, rebuild_saved: bool = True,
                               skip_saved: bool = False) -> None:
    """Exact match to compiled.engine.restore_dycore_state, staging directly into existing state buffers."""
    cp = _cp()
    from .compiled import engine as E
    st = dycore.atmosphere.state
    sv = dycore.atmosphere.saved
    prog_keys = ("rho", "rho_theta", "rho_u", "rho_w", "scalars")
    host_cast = {}
    into = {}
    for k in prog_keys:
        cur = getattr(st, k)
        arr = snap[k]
        if isinstance(cur, cp.ndarray) and isinstance(arr, np.ndarray):
            host_cast[k] = arr if arr.dtype == cur.dtype else arr.astype(cur.dtype, copy=False)
            into[k] = cur
        else:
            host_cast[k] = arr
    card = _stager().to_card_dict(host_cast, into=into)
    for k in prog_keys:
        cur = getattr(st, k)
        if isinstance(cur, cp.ndarray):
            if card[k] is not cur:
                cur[...] = card[k]
        else:
            setattr(st, k, card[k])
    st.time_seconds = float(snap["_time_seconds"][0])
    if skip_saved:
        return
    if rebuild_saved or f"saved.{E.SAVED_KEYS[0]}" not in snap:
        dycore.atmosphere.saved = dycore._rebuild_saved_diagnostics()
    else:
        sv_cast = {}
        sv_into = {}
        for k in E.SAVED_KEYS:
            cur = getattr(sv, k)
            arr = snap[f"saved.{k}"]
            if isinstance(cur, cp.ndarray) and isinstance(arr, np.ndarray):
                sv_cast[k] = arr if arr.dtype == cur.dtype else arr.astype(cur.dtype, copy=False)
                sv_into[k] = cur
            else:
                sv_cast[k] = arr
        sv_card = _stager().to_card_dict(sv_cast, into=sv_into)
        for k in E.SAVED_KEYS:
            cur = getattr(sv, k)
            if isinstance(cur, cp.ndarray):
                if sv_card[k] is not cur:
                    cur[...] = sv_card[k]
            else:
                setattr(sv, k, sv_card[k])

@lru_cache(maxsize=1)
def reset_names() -> frozenset:
    """The GFS pool fields the forecast's host resets at the start of every step (GfsV17Host._reset's lists)."""
    from woof.core.gfs_surface import _RESET_HUGE, _RESET_ONE, _RESET_ZERO
    from woof.core.gfs_v17_bind import surface_map
    names = {}
    for m in surface_map().values():
        for fld, a in m.items():
            names.setdefault(fld, a["standard_name"])
    return frozenset(names[f] for lst in (_RESET_HUGE, _RESET_ZERO, _RESET_ONE) for f in lst if f in names)


def _bytes_equal(a: np.ndarray, b: np.ndarray) -> bool:
    """Exact bitwise equality for NumPy arrays (distinguishes -0.0/+0.0 and distinct NaN payloads)."""
    if a is b:
        return True
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.size == 0:
        return True
    ac = a if a.flags.c_contiguous else np.ascontiguousarray(a)
    bc = b if b.flags.c_contiguous else np.ascontiguousarray(b)
    return bool(np.array_equal(ac.ravel().view(np.uint8), bc.ravel().view(np.uint8)))


def _shared_with_first(pool: dict, first: dict | None, prev: dict | None = None, *,
                       omit: frozenset[str] = frozenset()) -> dict:
    """A step's host checkpoint of a chunk's pool, sharing exact bitwise-identical arrays with ``first``
    (step-0 static/land fields) and ``prev`` (e.g. hourly radiation fields unchanged across steps)
    so the host keeps each identical array once without mutating the caller's ``pool`` dict."""
    out = {}
    for name, value in pool.items():
        if name in omit:
            continue
        if isinstance(value, np.ndarray):
            if first is not None:
                base = first.get(name)
                if isinstance(base, np.ndarray) and _bytes_equal(value, base):
                    out[name] = base
                    continue
            if prev is not None and prev is not first:
                pbase = prev.get(name)
                if isinstance(pbase, np.ndarray) and _bytes_equal(value, pbase):
                    out[name] = pbase
                    continue
        out[name] = value
    return out


def _device_free_bytes() -> int:
    try:
        return int(_cp().cuda.runtime.memGetInfo()[0])
    except Exception:
        return 0


#: card memory a physics column takes while a chunk runs its forward with nothing kept
FORWARD_BYTES_PER_COLUMN = 700_000


def free_forward_columns(ncol: int, own: int) -> int:
    """Columns in a physics chunk of a forward that keeps nothing: the fewest even chunks that fit in four fifths of the
    card memory left, never fewer columns than the window's ``own``.  0 memory read (no card answers) keeps ``own``."""
    if own <= 0 or own >= ncol:
        return own
    left = _device_free_bytes()
    try:
        left += int(_cp().get_default_memory_pool().free_bytes()) if left else 0
    except Exception:
        pass
    most = int(0.8 * left) // FORWARD_BYTES_PER_COLUMN
    if most <= own:
        return own
    chunks = max(1, -(-ncol // most))
    return max(own, -(-ncol // chunks))


def in_wide_chunks(op, ncol: int, owner, run):
    """``run()`` with the physics ``op`` working in the widest chunks :func:`free_forward_columns` finds room for, and
    its own chunk put back after.  A chunk that finds no room is halved, down to the window's own; ``owner`` keeps the
    width that fitted (``forward_columns_found``), so the next forward starts there.  Only for a forward that keeps
    nothing: the records of a kept one are by chunk, and so is the start pool, which is put aside for the run."""
    own = int(op.chunk_cols or 0)
    if not own or op.pool_for_columns is None:
        return run()
    cp = _cp()
    wide = min(free_forward_columns(ncol, own), getattr(owner, "forward_columns_found", None) or ncol)
    while wide > own:
        op.chunk_cols, kept, op.ck_pool = wide, op.ck_pool, []
        try:
            return run()
        except cp.cuda.memory.OutOfMemoryError:
            wide = max(own, wide // 2)
            owner.forward_columns_found = wide
        finally:
            op.chunk_cols, op.ck_pool = own, kept
        release_card()
    return run()


def release_card(*, min_free_bytes: int = 12 * 1024**3) -> None:
    """Drop what Python still holds in reference cycles (a step's bindings and twins), then give CuPy's cached
    blocks back, so the next derivative engine starts on what is really in use.
    Under WOOF_GFS_V17_ANALYTICAL_AD=1, gate on actual free VRAM headroom instead of total pool size
    to avoid 100+ useless gc.collect() + cudaFree/cudaMalloc storms per step on large-VRAM cards."""
    import gc, os
    if os.environ.get("WOOF_GFS_V17_ANALYTICAL_AD", "").strip().lower() in ("1", "true", "yes", "on") and os.environ.get("WOOF_GFS_V17_FORCE_FREE", "") != "1":
        if _device_free_bytes() >= int(min_free_bytes):
            return
        gc.collect()
        _cp().get_default_memory_pool().free_all_blocks()
        return
    gc.collect()
    _cp().get_default_memory_pool().free_all_blocks()


def physics_trim_floor(total_bytes: int, dynamics_bytes: int | None = None) -> int:
    """The free card memory (bytes) the reverse wants before a step's dynamics reverse: with less free, the window
    gives back what the physics keeps warm on the card (Window._trim_physics_card). Half the card, at least 16 GiB
    and at most 60% of it, raised to ``dynamics_bytes``: the room the door's price gives the dynamics' reverse of one
    step over the suite's tables and the thread stacks (Window.ad_dynamics_bytes). The price holds the larger of the
    physics and the dynamics, never both, so the physics' warm memory goes wherever the dynamics needs its room.
    THE BREAKAGE THIS PREVENTS (rc/0.7.12, param-grad --suite gfs_v17, 120 km x1.40962, 55 levels, 2 steps, physics
    chunks of 2,048 columns, the tape on a 32 GB card, 18 Dec 2026): priced 30,556 MiB of 32,149 free, the dynamics'
    reverse 19,397 MiB of it; the floor was 16 GiB (16,384 MiB), so what the physics' reverse of the window's second
    step left warm could stay on the card into the first step's dynamics reverse, which ran out of card memory
    seeding its gradients (CuPy: 180,233,216 bytes asked with 28,197,745,152 held, 256 s into the reverse). The
    second step's dynamics reverse, with no physics reverse before it, had passed the same allocation, and the
    1-step window ran at that price."""
    total = int(total_bytes)
    floor = min(int(total * 0.60), max(16 * 1024**3, int(total * 0.50)))
    return max(floor, int(dynamics_bytes or 0))


def make_cached_pool_for_columns(
    *,
    nlev: int,
    dt: float,
    start_time,
    latitude_deg,
    longitude_deg,
    cell_area_m2,
    terrain_height_m,
    start_file,
    ncell: int,
    numerics: str = "strict",
):
    """Build a ``pool_for_columns(cols)`` callback that reads ``start_file`` ONCE on host instead of
    re-opening NetCDF and rebuilding ``GfsV17Bindings``/``GfsGroup`` on every column chunk (81x at 60 km)."""
    import math
    from woof.core import gfs_v17_host as H
    from woof.core.gfs_v17_bind import _SLICES, _TRACER_SLICES, local_to_standard

    lat_all = np.asarray(latitude_deg, np.float64).reshape(-1)
    lon_all = np.asarray(longitude_deg, np.float64).reshape(-1)
    area_all = np.asarray(cell_area_m2, np.float64).reshape(-1)
    ter_all = np.asarray(terrain_height_m, np.float64).reshape(-1)
    start_path = str(start_file)
    cache: dict[str, Any] = {}

    if H._ocean_requested():
        raise RuntimeError(
            "gfs_v17 derivative windows do not yet support opt-in coupled ocean (WOOF_GFS_V17_OCEAN_GRID)"
        )

    _ORO_ORDER = (
        "gfs_var_ls", "gfs_oc1_ls", "gfs_oa1_ls", "gfs_oa2_ls", "gfs_oa3_ls", "gfs_oa4_ls", "gfs_ol1_ls",
        "gfs_ol2_ls", "gfs_ol3_ls", "gfs_ol4_ls", "gfs_theta", "gfs_gamma", "gfs_sigma", None,
        "gfs_varss", "gfs_oc1ss", "gfs_oa1ss", "gfs_oa2ss", "gfs_oa3ss", "gfs_oa4ss", "gfs_ol1ss",
        "gfs_ol2ss", "gfs_ol3ss", "gfs_ol4ss",
    )

    def _ensure_loaded():
        if cache:
            return
        from netCDF4 import Dataset
        tpl = H._template()
        scheme_maps = {sch: local_to_standard(sch) for sch in ("sfc_nst_pre", "sfc_nst", "sfc_nst_post", "noahmpdrv")}
        # P0-10: Condition every optional start-file variable on the EXACT same template guard as GfsV17Host._load_start!
        from woof.core.gfs_v17_bind import _SLICES as _BSL, _TRACER_SLICES as _BTSL
        _keep_slices = {"surface_air_pressure", "surface_dimensionless_exner_function"}
        tpl_arr_keys = (set(tpl["arrays"].keys()) - set(H._SKIP)) - ((set(_BSL) | set(_BTSL)) - _keep_slices)
        # GfsV17Host._load_start:247,256 unconditionally reads gfs_slmsk, gfs_weasd, gfs_snowd
        needed: set[str] = {"gfs_slmsk", "gfs_weasd", "gfs_snowd"}
        for cname, (std, _scale) in H._COMPANION.items():
            if std in tpl_arr_keys:
                needed.add(cname)
        if "sea_area_fraction" in tpl_arr_keys:
            needed.update(("gfs_landfrac", "gfs_lakefrac"))
        if "soil_temperature" in tpl_arr_keys:
            needed.update(f"gfs_stc{i}" for i in range(1, 5))
        if "volume_fraction_of_condensed_water_in_soil" in tpl_arr_keys:
            needed.update(f"gfs_smc{i}" for i in range(1, 5))
        if "volume_fraction_of_unfrozen_water_in_soil" in tpl_arr_keys:
            needed.update(f"gfs_slc{i}" for i in range(1, 5))
        if any(s in tpl_arr_keys for s in (
            "lwe_thickness_of_surface_snow_amount", "lwe_surface_snow",
            "water_equivalent_accumulated_snow_depth_over_land",
            "surface_snow_thickness_water_equivalent_over_land",
            "water_equivalent_accumulated_snow_depth_over_ice",
            "surface_snow_thickness_water_equivalent_over_ice",
        )):
            needed.update(("gfs_weasd", "gfs_snowd"))
        if "temperature_in_ice_layer" in tpl_arr_keys:
            needed.update(("gfs_tiice1", "gfs_tiice2"))
        if "statistical_measures_of_subgrid_orography_collection_array" in tpl_arr_keys:
            needed.update(nm for nm in _ORO_ORDER if nm is not None)
            needed.update(("gfs_elvmax", "gfs_orog"))
        for smap in scheme_maps.values():
            for local, std in smap.items():
                if std in tpl_arr_keys:
                    needed.add("gfs_" + local)
        nc_vars = {}
        with Dataset(start_path) as d:
            d.set_auto_mask(False)
            for vname in needed:
                if vname in d.variables:
                    nc_vars[vname] = np.asarray(d.variables[vname][...], np.float64)
        cache["tpl"] = tpl
        cache["nc_vars"] = nc_vars
        cache["scheme_maps"] = scheme_maps

    def pool_for_columns(cols):
        cp = _cp()
        _ensure_loaded()
        idx = np.asarray(cols, dtype=np.int64).reshape(-1)
        ncol = int(idx.size)
        full = (ncol == int(ncell) and np.array_equal(idx, np.arange(ncol, dtype=np.int64)))
        tpl = cache["tpl"]
        nc_vars = cache["nc_vars"]
        f: dict[str, Any] = dict(tpl["scalars"])
        for k, v in (
            ("vertical_layer_dimension", int(nlev)),
            ("vertical_interface_dimension", int(nlev) + 1),
            ("vertical_dimension_for_radiation", int(nlev)),
            ("horizontal_dimension", ncol),
            ("horizontal_loop_extent", ncol),
            ("number_of_points_in_x_direction_for_this_MPI_rank", ncol),
            ("number_of_x_points_for_current_cubed_sphere_tile", ncol),
        ):
            if k in f:
                f[k] = v
        dims = dict(tpl["dims"])
        dims.update(col=ncol, lev=int(nlev), levi=int(nlev) + 1)
        for k, (dnames, dtype) in tpl["arrays"].items():
            if k in H._SKIP:
                continue
            shape = tuple(dims[d] for d in dnames)
            if "col" not in dnames:
                small = tpl.get("small", {}).get(k)
                if small is not None:
                    arr = np.asarray(small, dtype=dtype)
                    f[k] = cp.asarray(arr) if arr.shape == shape else cp.zeros(shape, dtype=dtype)
                else:
                    f[k] = cp.zeros(shape, dtype=dtype)
            else:
                f[k] = cp.zeros(shape, dtype=np.int32 if dtype.startswith("int") else np.float64)
        for name in list(_SLICES) + list(_TRACER_SLICES):
            if name in f and name not in ("surface_air_pressure", "surface_dimensionless_exner_function"):
                del f[name]
        lat = np.radians(lat_all[idx])
        lon = np.mod(np.radians(lon_all[idx]), 2.0 * math.pi)
        area = area_all[idx]
        ter = ter_all[idx]
        put_h = lambda k, v: f.__setitem__(k, cp.asarray(np.ascontiguousarray(v)))
        put_h("latitude", lat); put_h("longitude", lon)
        put_h("latitude_in_degree", np.degrees(lat)); put_h("longitude_in_degree", np.degrees(lon))
        put_h("sine_of_latitude", np.sin(lat)); put_h("cosine_of_latitude", np.cos(lat))
        put_h("cell_area", area); put_h("characteristic_grid_lengthscale", np.sqrt(area))
        put_h("height_above_mean_sea_level", ter)

        def col(name):
            arr = nc_vars[name].reshape(-1)
            return arr[:ncol] if full else arr[idx]

        for name, (std, scale) in H._COMPANION.items():
            if name in nc_vars and std in f:
                f[std][...] = cp.asarray(col(name) * scale).astype(f[std].dtype)
        slmsk = col("gfs_slmsk")
        f["sea_land_ice_mask"][...] = cp.asarray(np.rint(slmsk).astype(np.int32))
        f["sea_area_fraction"][...] = cp.asarray(1.0 - col("gfs_landfrac") - col("gfs_lakefrac"))
        for k_s in range(4):
            f["soil_temperature"][k_s] = cp.asarray(col("gfs_stc%d" % (k_s + 1)))
            f["volume_fraction_of_condensed_water_in_soil"][k_s] = cp.asarray(col("gfs_smc%d" % (k_s + 1)))
            f["volume_fraction_of_unfrozen_water_in_soil"][k_s] = cp.asarray(col("gfs_slc%d" % (k_s + 1)))
        land_m = slmsk == 1
        icy_m = slmsk == 2
        weasd, snowd = col("gfs_weasd"), col("gfs_snowd")
        for std, val in (("lwe_thickness_of_surface_snow_amount", weasd),
                         ("lwe_surface_snow", snowd),
                         ("water_equivalent_accumulated_snow_depth_over_land", np.where(land_m, weasd, 0.0)),
                         ("surface_snow_thickness_water_equivalent_over_land", np.where(land_m, snowd, 0.0)),
                         ("water_equivalent_accumulated_snow_depth_over_ice", np.where(icy_m, weasd, 0.0)),
                         ("surface_snow_thickness_water_equivalent_over_ice", np.where(icy_m, snowd, 0.0))):
            if std in f:
                f[std][...] = cp.asarray(val)
        ti = f.get("temperature_in_ice_layer")
        if ti is not None:
            ti[0] = cp.asarray(col("gfs_tiice1")); ti[1] = cp.asarray(col("gfs_tiice2"))
        for scheme, smap in cache["scheme_maps"].items():
            for local, std in smap.items():
                name = "gfs_" + local
                if name not in nc_vars or std not in f:
                    continue
                arr = nc_vars[name]
                v = arr[:ncol] if full else arr[idx]
                v = v.reshape(v.shape[0], -1).T if v.ndim == 2 else v.reshape(-1)
                f[std][...] = cp.asarray(np.ascontiguousarray(v)).astype(f[std].dtype)
        hp = f["statistical_measures_of_subgrid_orography_collection_array"]
        order = ["gfs_var_ls", "gfs_oc1_ls", "gfs_oa1_ls", "gfs_oa2_ls", "gfs_oa3_ls", "gfs_oa4_ls", "gfs_ol1_ls",
                 "gfs_ol2_ls", "gfs_ol3_ls", "gfs_ol4_ls", "gfs_theta", "gfs_gamma", "gfs_sigma", None,
                 "gfs_varss", "gfs_oc1ss", "gfs_oa1ss", "gfs_oa2ss", "gfs_oa3ss", "gfs_oa4ss", "gfs_ol1ss",
                 "gfs_ol2ss", "gfs_ol3ss", "gfs_ol4ss"]
        for j, name in enumerate(order):
            if name is not None and name in nc_vars:
                hp[j] = cp.asarray(col(name))
        hp[13] = cp.asarray(np.maximum(col("gfs_elvmax") - col("gfs_orog"), 0.0))
        if "standard_deviation_of_subgrid_orography" in f:
            f["standard_deviation_of_subgrid_orography"][...] = hp[0]
        for std, val in (("surface_longwave_emissivity_over_land", 0.95), ("surface_longwave_emissivity_over_ice", 0.96),
                         ("surface_longwave_emissivity_over_water", 0.97),
                         ("surface_albedo_direct_visible_over_land", 0.2), ("surface_albedo_diffuse_visible_over_land", 0.2),
                         ("surface_albedo_direct_NIR_over_land", 0.3), ("surface_albedo_diffuse_NIR_over_land", 0.3)):
            if std in f:
                f[std][...] = val
        lf, fi = f["land_area_fraction"], f["sea_ice_area_fraction_of_sea_area_fraction"]
        wf = (1.0 - lf) * (1.0 - fi)
        f["surface_roughness_length"][...] = (lf * f["surface_roughness_length_over_land"]
                                              + (1.0 - lf) * fi * f["surface_roughness_length_over_ice"]
                                              + wf * f["surface_roughness_length_over_water"])
        f["surface_skin_temperature_over_water"][...] = cp.maximum(f["sea_surface_temperature"], 271.2)
        f["surface_skin_temperature_after_iteration_over_water"][...] = f["surface_skin_temperature_over_water"]
        f["surface_skin_temperature_after_iteration_over_land"][...] = f["surface_skin_temperature_over_land"]
        f["surface_skin_temperature_after_iteration_over_ice"][...] = f["surface_skin_temperature_over_ice"]
        for name in ("timestep_for_physics", "timestep_for_dynamics"):
            f[name] = float(dt)
        for name in ("number_of_timesteps_between_shortwave_radiation_calls",
                     "number_of_timesteps_between_longwave_radiation_calls"):
            f[name] = max(int(round(float(f["period_of_shortwave_radiation_calls"]) / float(dt))), 1)
        host = H.GfsV17Host.__new__(H.GfsV17Host)
        host.cp, host.f, host.kdt, host.dt, host.start_time = cp, f, 0, float(dt), start_time
        host._clock(0.0)
        host._reset()
        return dict(f)

    pool_for_columns._cache = cache
    return pool_for_columns


def memlog(tag: str, eng=None) -> None:
    """With WOOF_HEX_GFS_V17_MEMLOG=1: the card memory this process holds in CuPy's pool, at the window's stages
    (and, given a derivative engine, what it keeps on the card for its reverse)."""
    import os
    if os.environ.get("WOOF_HEX_GFS_V17_MEMLOG") != "1":
        return
    pool = _cp().get_default_memory_pool()
    kept = ""
    if eng is not None and hasattr(eng, "kept_on_card"):
        kept = "; engine keeps " + ", ".join(f"{k} {v / 2**20:,.0f} MiB" for k, v in eng.kept_on_card().items())
    print(f"gfs_v17 window memory: {tag}: used {pool.used_bytes() / 2**20:,.0f} MiB, held "
          f"{pool.total_bytes() / 2**20:,.0f} MiB{kept}", flush=True)
    if os.environ.get("WOOF_HEX_GFS_V17_MEMCENSUS") == "1":
        for line in card_census():
            print(f"gfs_v17 window memory:   {line}", flush=True)


def card_census(top: int = 30) -> list[str]:
    """With WOOF_HEX_GFS_V17_MEMCENSUS=1 (beside MEMLOG): the card arrays this process holds, grouped by shape and
    type, largest groups first (each block of card memory counted once), so a window that does not fit says what
    fills the card."""
    import gc
    cp = _cp()
    seen: dict[int, tuple] = {}
    for obj in gc.get_objects():
        try:
            if not isinstance(obj, cp.ndarray) or obj.data is None or obj.data.mem is None:
                continue
            mem = obj.data.mem
            key = int(mem.ptr)
            size = int(mem.size)
            if key not in seen or obj.nbytes > seen[key][2]:
                seen[key] = (tuple(obj.shape), str(obj.dtype), int(obj.nbytes), size)
        except Exception:   # an array being torn down
            continue
    groups: dict[tuple, list[int]] = {}
    for shape, dtype, _nb, size in seen.values():
        g = groups.setdefault((shape, dtype), [0, 0])
        g[0] += 1
        g[1] += size
    total = sum(g[1] for g in groups.values())
    rows = sorted(groups.items(), key=lambda kv: -kv[1][1])[:top]
    out = [f"census: {len(seen):,} blocks, {total / 2**20:,.0f} MiB in live arrays"]
    out += [f"{g[1] / 2**20:9,.0f} MiB  {g[0]:5d} x {shape} {dtype}" for (shape, dtype), g in rows]
    return out


def nbytes(tree, seen: set | None = None) -> int:
    """Bytes held by the arrays of a nested dict/list of arrays, each array counted once."""
    seen = set() if seen is None else seen
    if isinstance(tree, Mapping):
        return sum(nbytes(v, seen) for v in tree.values())
    if isinstance(tree, (list, tuple)):
        return sum(nbytes(v, seen) for v in tree)
    if id(tree) in seen:
        return 0
    seen.add(id(tree))
    return int(getattr(tree, "nbytes", 0) or 0)


@dataclass
class WindowPhysics(C.StepPhysicsOperator):
    """The coupled step's physics (:class:`StepPhysicsOperator`, unchanged) over a window, checkpointed and chunked.

    ``pool_for_columns(cols)`` gives the GFS pool of the window's first step for the mesh columns ``cols`` (the
    gfs_v17 start's surface and land state, as the forecast's host makes it); it is called at step 0 of every
    forward, so a nudged forward starts from the same pool.  ``keep`` False runs the physics without keeping the
    checkpoints (a nudged forward of the check)."""

    pool_for_columns: Callable[[np.ndarray], dict] | None = None
    land: Any = None   # GFS's land mask of the radii's droplet number, per mesh column (float32 1 land, 0 not)
    chunk_cols: int = 0
    keep: bool = True
    ck_atm: list = field(default_factory=list)
    ck_scal: list = field(default_factory=list)
    ck_pool: list = field(default_factory=list)      # [step][chunk] -> host dict of the carried pool fields
    ck_mp: list = field(default_factory=list)        # [step][chunk] -> host record of the after-microphysics step
    after_atm: dict = field(default_factory=dict)     # chunk -> the atmosphere fields phase one left, until then
    carried: dict = field(default_factory=dict)       # chunk -> host dict of the pool fields carried to the next step
    ncol: int = 0
    seconds: dict = field(default_factory=lambda: {"record": 0.0, "replay": 0.0, "tl": 0.0, "ad": 0.0})
    peak_carried_bytes: int = 0
    start_time: Any = None   # the forecast's start: the host's clock fields each step (None: the pool's as given)
    sigma: Any = None        # the drag's vertical coordinate, from the window's first step over the whole mesh
    _pool0_gpu: dict = field(default_factory=dict)    # chunk -> GPU snapshot of step-0 pool for fast diff & replay
    _fast_gpu_resident: bool | None = None            # sticky per-window residency decision (no mid-window flip)

    def reset(self, keep: bool = True) -> None:
        self.keep = keep
        self.ck_atm, self.ck_scal, self.ck_pool, self.carried = [], [], [], {}
        self.ck_mp, self.after_atm = [], {}
        self._pool0_gpu = {}
        self._fast_gpu_resident = None

    def _single_chunk_gpu_fast(self, ncol: int | None = None) -> bool:
        """Whether carried pools & base pool0 stay GPU-resident across steps (sticky per window).

        On large cards (>= 24 GiB free VRAM), keeps carried pools GPU-resident for BOTH single-chunk
        AND multi-chunk runs up to 200,000 columns (~0.4 GiB at 120 km, ~1.6 GiB at 60 km),
        eliminating tens of GB of per-step PCIe D2H/H2D round-trips!
        """
        n = int(ncol if ncol is not None else self.ncol)
        if n > 200_000 and len(column_chunks(n, self.chunk_cols)) != 1:
            return False
        if self._fast_gpu_resident is not None:
            return bool(self._fast_gpu_resident)
        return _fast_ckpt_enabled() and _large_card()

    def flush_carried_to_host(self) -> None:
        """Move any GPU-resident carried pool dicts to host (once at end of record_forward)."""
        cp = _cp()
        for c, d in list(self.carried.items()):
            if isinstance(d, Mapping) and any(isinstance(v, cp.ndarray) for v in d.values()):
                self.carried[c] = _to_host(d)

    def _host_step(self, pool: dict, k: int, dt: float) -> None:
        """What the forecast's host does to its pool at the start of every step besides the hand-over
        (woof.core.gfs_v17_host.GfsV17Host.phase_one: _clock, the vertical coordinate at the first step, _reset),
        by the host's own code on this chunk's pool. None of it is differentiable (times, a held coordinate,
        constants); the reset fields' derivatives are zeroed at the same point (tl_step, ad_step)."""
        if self.start_time is None:
            return
        cp = _cp()
        from woof.core.gfs_v17_host import GfsV17Host
        host = GfsV17Host.__new__(GfsV17Host)
        host.cp, host.f, host.kdt, host.dt, host.start_time = cp, pool, int(k), float(dt), self.start_time
        host._clock(float(k) * float(dt))
        if self.sigma is not None:
            b = cp.asarray(self.sigma)
            for name in ("sigma_pressure_hybrid_coordinate_b_coefficient", "sigma_pressure_hybrid_vertical_coordinate"):
                if name in pool:
                    pool[name][...] = b
            if "sigma_pressure_hybrid_coordinate_a_coefficient" in pool:
                pool["sigma_pressure_hybrid_coordinate_a_coefficient"][...] = 0.0
        host._reset()

    def _chunk_views(self, width: int) -> dict:
        """Point the step's per-column inputs at the chunk being run (the radiation's mesh cell numbers ``cells``
        with ``nmesh`` the whole mesh, and any per-column field dict such as TEMPO's radii ``radii``); returns the
        whole-mesh values to put back. The chunk is ``self.chunk_slice`` of ``self.ncol`` columns."""
        sl = getattr(self, "chunk_slice", None)
        if sl is None or (sl.stop - sl.start) == self.ncol:
            return {}
        whole = {}
        if hasattr(self, "cells"):
            whole["cells"] = self.cells
            cells = np.arange(self.ncol) if self.cells is None else np.asarray(self.cells)
            self.cells = cells[sl]
            if hasattr(self, "nmesh"):
                whole["nmesh"] = self.nmesh
                self.nmesh = self.ncol if self.nmesh is None else self.nmesh
        radii = getattr(self, "radii", None)
        if isinstance(radii, Mapping):
            whole["radii"] = radii
            self.radii = {name: _cols_of(value, self.ncol, sl) for name, value in radii.items()}
        return whole

    # ---- TEMPO's radii for the radiation step, with their tangent and adjoint
    def _radii_inputs(self, atm_c: dict, scal_c: dict):
        """The radii's inputs as the forecast forms them on a radiation step (woof.core.tempo.gfs_radiation_radii:
        theta and pressure of the state radiation sees, TEMPO's Exner of that pressure, the dry mixing ratios of
        vapour, cloud water, ice, snow and the ice number; the other slots zero): (fields, theta, pii, p)."""
        cp = _cp()
        from woof.ad.tempo_gfs.runtime import IN_FIELDS
        T = cp.asarray(atm_c["temperature"], cp.float64)
        ex = cp.asarray(atm_c["exner"], cp.float64)
        p32 = cp.ascontiguousarray(cp.asarray(atm_c["pressure"], cp.float32))
        p = cp.ascontiguousarray(p32.astype(cp.float64))
        # The forecast hands TEMPO its binary32 theta and TEMPO's own binary32 Exner of the binary32 pressure
        # (TempoRuntime.exner), and the column takes their binary64 product as temperature (tempo_pack_adapter).
        # The same two numbers here: theta is the binary32 word the hand-over's binary64 product was made from
        # (the quotient is within one binary64 rounding of it), the Exner comes from the same routine.  THE
        # BREAKAGE THIS PREVENTS (60 km, 2 Dec 2026): a binary64 power in place of the binary32 Exner moved the
        # temperature the radii see by up to 6e-8 of itself, and with it ice and snow radii by a binary32
        # rounding in part of the cloudy columns, so the radiation of the window was not the forecast's there.
        th = (T / ex).astype(cp.float32).astype(cp.float64)
        pii32 = cp.empty_like(p32)
        self._radii_twin(int(p32.shape[0])).rt.exner(p32, pii32)
        pii = pii32.astype(cp.float64)
        fields = {name: cp.zeros_like(p) for name in IN_FIELDS}
        fields["t"] = cp.ascontiguousarray(th * pii)
        fields["p"] = p
        for name in ("qv", "qc", "qi", "qs", "ni"):
            if name in scal_c:
                fields[name] = cp.ascontiguousarray(cp.asarray(scal_c[name], cp.float64))
        return fields, th, pii, p

    def _radii_twin(self, nz: int):
        # Share ONLY immutable TempoRuntime (3.7 s blob build, 934 MiB of tables) with phase two and across windows;
        # each WindowPhysics keeps its own private TempoGfsTwin (_work/_states/slab/g_ad)!
        tw = getattr(self, "_radii_tw", None)
        if tw is None or getattr(self, "_radii_nz", None) != int(nz):
            from woof.ad.tempo_gfs.runtime import TempoGfsTwin
            tw = tempo_sweep.one_thread_blocks(TempoGfsTwin(tempo_sweep.shared_runtime(int(nz)), int(nz)))
            self._radii_nz = int(nz)
            self._radii_tw = tw
        return tw

    def _record_radii(self, k: int, atm_c: dict, scal_c: dict, dt: float, *, keep_record: bool = True) -> None:
        """On a radiation step: TEMPO's radii of this chunk (GFS v17's radiation pre-step, by the radii twin's own
        record, binary64), handed to the radiation step as ``radii``, the record kept for the tangent and adjoint.
        With ``keep_record=False`` (initial primal-only forward), skips Wengert-tape capture and compaction."""
        self._radii_rec = None
        if not hasattr(self, "radii") or self.land is None or not self._is_radiation_step(k, dt):
            return
        cp = _cp()
        from woof.ad.gfs_v17.radiation.step import RADII
        fields, th, pii, p = self._radii_inputs(atm_c, scal_c)
        nz, n = (int(s) for s in fields["t"].shape)
        sl = getattr(self, "chunk_slice", None) or slice(0, n)
        land = cp.asarray(np.asarray(self.land, np.float32)[sl])
        tile = 16384
        # Serialize per-device access to TempoGfsTwin (CuPy RawModule caches module-global `g_ad`!)
        dev_id = int(cp.cuda.Device().id) if hasattr(cp, "cuda") else 0
        with _radii_lock(dev_id):
            try:
                if not keep_record:
                    # Primal-only initial forward: NEVER allocate/prune the 4+ GiB FP64 Wengert tape!
                    tw = self._radii_twin(nz)
                    if n <= tile:
                        rt = tw.record_radii(fields, land, np.arange(n, dtype=np.int32), keep=False)
                        y = rt["yout"].reshape(3, nz, n)
                    else:
                        y = cp.empty((3, nz, n), dtype=cp.float64)
                        for c0 in range(0, n, tile):
                            c1 = min(n, c0 + tile)
                            # P0-01: driver.cuh indexes land[cols[t]], so ALWAYS pass full outer-chunk `land`!
                            rt = tw.record_radii(fields, land, np.arange(c0, c1, dtype=np.int32), keep=False)
                            y[:, :, c0:c1] = rt["yout"].reshape(3, nz, c1 - c0)
                    self.radii = {name: cp.ascontiguousarray(y[i].astype(cp.float32).astype(cp.float64))
                                  for i, (_, name) in enumerate(RADII)}
                    return
                if n <= tile and not self._radii_again:
                    rec = self._radii_twin(nz).record_radii(fields, land, np.arange(n))
                    y = rec["yout"].reshape(3, nz, n)
                else:
                    y = cp.empty((3, nz, n), dtype=cp.float64)
                    tw = self._radii_twin(nz)
                    for c0 in range(0, n, tile):
                        c1 = min(n, c0 + tile)
                        # P0-01: driver.cuh indexes land[cols[t]], so ALWAYS pass full outer-chunk `land`!
                        rt = tw.record_radii(fields, land, np.arange(c0, c1, dtype=np.int32), keep=False)
                        y[:, :, c0:c1] = rt["yout"].reshape(3, nz, c1 - c0)
                    rec = {"tiled": True, "fields": fields, "land": land, "tile": tile}
            finally:
                if hasattr(cp, "cuda") and hasattr(cp.cuda, "get_current_stream"):
                    cp.cuda.get_current_stream().synchronize()
        self.radii = {name: cp.ascontiguousarray(y[i].astype(cp.float32).astype(cp.float64))
                      for i, (_, name) in enumerate(RADII)}
        self._radii_rec = (rec, th, pii, p, atm_c["exner"], nz, n)

    #: True while a chunk is replayed for a reverse whose two largest tapes take turns on the card: the radii are then
    #: recorded with nothing kept, and once more where their adjoint reads the record (:meth:`_radii_ad`)
    _radii_again: bool = False

    def _replay_for_reverse(self, k: int, c: int, sl: slice, dt: float, in_turn: bool):
        self._radii_again = bool(in_turn)
        try:
            return self._replay(k, c, sl, dt)
        finally:
            self._radii_again = False

    def _drop_convection_tape(self) -> None:
        """Give back the convection adjoint's tape (80,000 operations a column: 5,000 MiB at 2,048 columns) once a
        chunk's reverse has read it.  The twin is made again for the next chunk; its compiled kernel stays.

        THE BREAKAGE THIS PREVENTS (19 December 2026, 120 km x1.40962, chunks of 2,048 columns, host offload, a card
        of 24,100 MiB): this tape and the radii's, read one after the other, were on the card together; the physics
        reverse ran out with 22,346 MiB held and 1,250 asked, where the door had priced the whole window at 22,981."""
        from woof.ad.samf_twin import SamfChainTwin
        steps = getattr(self, "step_twins", None) or {}   # the replayed step's own twins, as a window makes them, and
        twins = [twin for step in (steps.values() if isinstance(steps, dict) else steps)   # the fast adjoint's shared ones
                 for twin in (getattr(step, "twins", None) or {}).values()]
        for twin in twins + list((getattr(self, "_shared_twins", None) or {}).values()):
            cache = getattr(twin, "_twin_cache", None)
            if not isinstance(cache, dict):
                continue
            for key in [key for key, inner in cache.items() if isinstance(inner, SamfChainTwin)]:
                inner = cache.pop(key)
                for name in ("_tl", "_ad"):
                    if getattr(twin, name, None) is inner:
                        setattr(twin, name, None)

    def _drop_radii_tape(self) -> None:
        """Give back what the radii's twin keeps (RADII_BUFFERS) once its adjoint is done with the chunk."""
        twin = getattr(self, "_radii_tw", None)
        for name in RADII_BUFFERS:
            if hasattr(twin, name):
                setattr(twin, name, None)

    def _radii_held(self) -> bool:
        """The damped reverse (WOOF_AD_STABILIZE) takes the cloud particles' radii as the forecast had them.  TEMPO's
        ice radius goes as (qi / ni)^(1/3), so its derivative is the radius over 3 qi, without bound where the ice is
        about to vanish: on a 120 km mesh it put single columns into the gradient that an edit of 1 K does not follow.
        The radiation still answers the cloud's mass; only the particles' size is held."""
        policy = getattr(self, "stabilize_policy", None)
        return bool(getattr(policy, "enabled", False))

    def _radii_tl(self, d_pool, datm_c: dict, dscal_c: dict) -> None:
        if getattr(self, "_radii_rec", None) is None or d_pool is None:
            return
        cp = _cp()
        from woof.core import constants as K
        from woof.ad.gfs_v17.radiation.step import RADII
        if self._radii_held():
            nz, n = self._radii_rec[-2:]
            for _, name in RADII:
                d_pool.shapes[name] = (nz, n)
                d_pool(name)[...] = 0.0
            return
        from woof.ad.tempo_gfs.runtime import IN_FIELDS
        rec, th, pii, p, ex, nz, n = self._radii_rec
        T = th * cp.asarray(ex, cp.float64)
        ex = cp.asarray(ex, cp.float64)
        z = lambda key, src: cp.asarray(src[key], cp.float64) if key in src else cp.zeros((nz, n))
        dT, dex, dp = z("temperature", datm_c), z("exner", datm_c), z("pressure", datm_c)
        dth = (dT - th * dex) / ex
        dpii = float(K.RCP) * pii / p * dp
        rows = {"t": dth * pii + th * dpii, "p": dp}
        for name in ("qv", "qc", "qi", "qs", "ni"):
            rows[name] = z(name, dscal_c)
        xdot = cp.zeros((len(IN_FIELDS) * nz, n), cp.float64)
        for j, name in enumerate(IN_FIELDS):
            if name in rows:
                xdot[j * nz:(j + 1) * nz] = rows[name]
        dev_id = int(cp.cuda.Device().id) if hasattr(cp, "cuda") else 0
        with _radii_lock(dev_id):
            try:
                if isinstance(rec, dict) and rec.get("tiled"):
                    tw = self._radii_twin(nz)
                    tile = int(rec["tile"])
                    ydot = cp.empty((3, nz, n), dtype=cp.float64)
                    for c0 in range(0, n, tile):
                        c1 = min(n, c0 + tile)
                        # P0-01: driver.cuh indexes land[cols[t]], so ALWAYS pass full outer-chunk rec["land"]!
                        rt = tw.record_radii(rec["fields"], rec["land"], np.arange(c0, c1, dtype=np.int32))
                        ydot[:, :, c0:c1] = tw.tl(rt, cp.ascontiguousarray(xdot[:, c0:c1])).reshape(3, nz, c1 - c0)
                else:
                    ydot = self._radii_twin(nz).tl(rec, xdot).reshape(3, nz, n)
            finally:
                if hasattr(cp, "cuda") and hasattr(cp.cuda, "get_current_stream"):
                    cp.cuda.get_current_stream().synchronize()
        for i, (_, name) in enumerate(RADII):
            d_pool.shapes[name] = (nz, n)
            d_pool(name)[...] = ydot[i]
        del T

    def _radii_ad(self, a_pool, aatm_c: dict, ascal_c: dict) -> None:
        if getattr(self, "_radii_rec", None) is None or a_pool is None:
            return
        cp = _cp()
        from woof.core import constants as K
        from woof.ad.gfs_v17.radiation.step import RADII
        from woof.ad.tempo_gfs.runtime import IN_FIELDS
        if self._radii_held():
            for _, name in RADII:
                if name in a_pool:
                    a_pool[name][...] = 0.0
            return
        rec, th, pii, p, ex, nz, n = self._radii_rec
        ex = cp.asarray(ex, cp.float64)
        ybar = cp.zeros((3 * nz, n), cp.float64)
        for i, (_, name) in enumerate(RADII):
            if name in a_pool:
                ybar[i * nz:(i + 1) * nz] = a_pool[name]
                a_pool[name][...] = 0.0
        dev_id = int(cp.cuda.Device().id) if hasattr(cp, "cuda") else 0
        with _radii_lock(dev_id):
            try:
                if isinstance(rec, dict) and rec.get("tiled"):
                    tw = self._radii_twin(nz)
                    tile = int(rec["tile"])
                    xbar = cp.empty((len(IN_FIELDS) * nz, n), dtype=cp.float64)
                    for c0 in range(0, n, tile):
                        c1 = min(n, c0 + tile)
                        # P0-01: driver.cuh indexes land[cols[t]], so ALWAYS pass full outer-chunk rec["land"]!
                        rt = tw.record_radii(rec["fields"], rec["land"], np.arange(c0, c1, dtype=np.int32))
                        xbar[:, c0:c1] = tw.adj(rt, cp.ascontiguousarray(ybar[:, c0:c1]))
                else:
                    xbar = self._radii_twin(nz).adj(rec, ybar)
            finally:
                if hasattr(cp, "cuda") and hasattr(cp.cuda, "get_current_stream"):
                    cp.cuda.get_current_stream().synchronize()
        row = lambda name: xbar[IN_FIELDS.index(name) * nz:(IN_FIELDS.index(name) + 1) * nz]
        a_t, a_p = row("t"), row("p").copy()
        a_th = a_t * pii
        a_p += a_t * th * float(K.RCP) * pii / p
        T = th * ex
        add = lambda d, key, v: d.__setitem__(key, (cp.asarray(d[key], cp.float64) + v) if key in d else v)
        add(aatm_c, "temperature", a_th / ex)
        add(aatm_c, "exner", -a_th * T / (ex * ex))
        add(aatm_c, "pressure", a_p)
        for name in ("qv", "qc", "qi", "qs", "ni"):
            add(ascal_c, name, row(name))

    def _zero_reset(self, pool) -> None:
        if pool is None or self.start_time is None:
            return
        for name in reset_names():
            if name in pool:
                pool[name][...] = 0.0

    # ---- one chunk of one step through the unchanged StepPhysicsOperator
    def _record_chunk(self, k: int, atm_c: dict, scal_c: dict, pool: dict, dt: float, *,
                      record_trajectory: bool = True):
        """Run StepPhysicsOperator.forward_step on one chunk with ``pool`` as its carried GFS fields; returns
        (tendencies, objects recorded for this step, the pool fields to carry)."""
        self._host_step(pool, k, dt)
        lists = ("step_twins", "step_rad_twins", "step_rad_snaps", "step_mp_twins", "step_atm", "step_scal",
                 "step_gfs_after", "step_stab_weights")
        for name in lists:
            setattr(self, name, [])
        init = self.pool_init_fn
        radii_before = getattr(self, "radii", None)
        had_radii = hasattr(self, "radii") and self.land is not None and self._is_radiation_step(k, dt)
        whole: dict = {}
        try:
            self.persistent_fields = pool
            self.pool_init_fn = (lambda _a, _s: pool) if k == 0 else None
            whole = self._chunk_views(int(atm_c["temperature"].shape[-1]))
            self._record_radii(k, atm_c, scal_c, dt, keep_record=record_trajectory)
            tend = C.StepPhysicsOperator.forward_step(self, k, atm_c, scal_c, dt,
                                                      record_trajectory=record_trajectory)
        finally:
            self.pool_init_fn = init
            if had_radii or getattr(self, "_radii_rec", None) is not None:
                self.radii = radii_before
            for name, value in whole.items():
                setattr(self, name, value)
            self._after_phase_one = None
        recorded = {name: getattr(self, name)[-1] for name in lists}
        carry = dict(self.persistent_fields)
        for name in lists:
            setattr(self, name, [])
        self.persistent_fields = {}
        return tend, recorded, carry

    def _chunk_pool(self, k: int, c: int, sl: slice, cols: np.ndarray) -> dict:
        cp = _cp()
        if k == 0 and not self.keep and self.ck_pool and c < len(self.ck_pool[0]):
            if c in self._pool0_gpu:
                return {n: (v.copy() if isinstance(v, cp.ndarray) else v) for n, v in self._pool0_gpu[c].items()}
            return _to_card(self.ck_pool[0][c])   # a nudged forward: the recorded start pool (the same columns' file)
        if k == 0:
            if self.pool_for_columns is None:
                raise WindowError("the window has no GFS start pool (pool_for_columns)")
            return self.pool_for_columns(cols)
        return _to_card(self.carried[c])

    def forward_step(self, k: int, atm: dict, scal: dict, dt: float) -> dict[str, Any]:
        cp = _cp()
        t0 = time.perf_counter()
        ncol = int(atm["temperature"].shape[-1])
        self.ncol = ncol
        out: dict[str, Any] = {}
        from woof.core import gfs_v17_host as _gvh
        if _gvh._ocean_requested():
            raise RuntimeError(
                "gfs_v17 derivative windows do not yet support opt-in coupled ocean (WOOF_GFS_V17_OCEAN_GRID)"
            )
        chunks = column_chunks(ncol, self.chunk_cols)
        if k == 0 and self.keep:
            nlev_est = int(atm["temperature"].shape[0])
            # Byte-based admission: reserve >= 24 GiB headroom beyond _pool0_gpu + carry + deriv pools
            est_resident_bytes = int(ncol) * max(nlev_est, 1) * 5500
            free_now = _device_free_bytes()
            admit_bytes = (free_now >= est_resident_bytes + 24 * (1024**3))
            self._fast_gpu_resident = (
                _fast_ckpt_enabled() and _large_card() and admit_bytes
                and (len(chunks) == 1 or ncol <= 200_000)
            )
        fast_gpu = self._single_chunk_gpu_fast(ncol)
        if k == 0 and self.start_time is not None:
            # GfsV17Host.phase_one at kdt 1, by its own expression on the pressures it reads: the forecast's static
            # coordinate (woof.hex.gfs_v17_drag_coordinate) when the door handed the vertical grid, so the window and
            # the forecast hold one coordinate and no start's column moves it
            from woof.core import gfs_v17_whole_mesh as _whole
            rdzw = getattr(self, "drag_rdzw", None)
            if rdzw is not None:
                from .. import gfs_v17_drag_coordinate as _drag
                _whole.register(interface_pressure=_drag.reference_interface_pressure(rdzw, ncol))
            pi = _whole.interface_pressure(cp.asarray(atm["p_interface"], cp.float64), nmesh=ncol)
            self.sigma = cp.asnumpy(pi.mean(axis=1) / pi[0].mean())
        if self.keep:
            self.ck_atm.append(_to_host(atm))
            self.ck_scal.append(_to_host(scal))
            self.ck_pool.append([])
        for c, sl in enumerate(chunks):
            self.chunk_slice = sl
            cols = np.arange(sl.start or 0, sl.stop, dtype=np.int64)
            atm_c = {n: _cols_of(v, ncol, sl) for n, v in atm.items()}
            scal_c = {n: _cols_of(v, ncol, sl) for n, v in scal.items()}
            # Multi-chunk k > 0 host carry is ALREADY on host (immutable pre-step state): form ck_pool[k][c]
            # directly BEFORE uploading, eliminating an entire redundant GPU->host round-trip per chunk!
            host_carry_pre = (
                self.carried.get(c)
                if (k > 0 and not fast_gpu and isinstance(self.carried.get(c), Mapping)
                    and not any(isinstance(v, cp.ndarray) for v in self.carried[c].values()))
                else None
            )
            if self.keep and host_carry_pre is not None:
                prev_ck = self.ck_pool[k - 1][c] if (k > 0 and len(self.ck_pool) > k - 1 and c < len(self.ck_pool[k - 1])) else None
                self.ck_pool[k].append(_shared_with_first(
                    host_carry_pre, self.ck_pool[0][c], prev_ck, omit=_CHECKPOINT_OMIT))
            pool = self._chunk_pool(k, c, sl, cols)
            if k == 0:
                # Break any view/duplicate aliases returned by pool_for_columns so initial
                # forward, forward_from, and _replay ALWAYS execute on identical independent pool buffers!
                pool = _detach_views_gpu(pool)
            if self.keep and host_carry_pre is None:
                if fast_gpu:
                    if k == 0:
                        self._pool0_gpu[c] = {n: (v.copy() if isinstance(v, cp.ndarray) else v)
                                              for n, v in pool.items() if n not in _CHECKPOINT_OMIT}
                        self.ck_pool[0].append(_to_host({n: v for n, v in pool.items() if n not in _CHECKPOINT_OMIT}))
                    elif c in self._pool0_gpu:
                        filtered = {n: v for n, v in pool.items() if n not in _CHECKPOINT_OMIT}
                        self.ck_pool[k].append(_diff_pool_against_base_gpu(filtered, self._pool0_gpu[c], self.ck_pool[0][c]))
                    else:
                        prev_ck = self.ck_pool[k - 1][c] if (k > 0 and c < len(self.ck_pool[k - 1])) else None
                        self.ck_pool[k].append(_shared_with_first(
                            _to_host({n: v for n, v in pool.items() if n not in _CHECKPOINT_OMIT}),
                            self.ck_pool[0][c] if k else None, prev_ck))
                else:
                    prev_ck = self.ck_pool[k - 1][c] if (k > 0 and c < len(self.ck_pool[k - 1])) else None
                    self.ck_pool[k].append(_shared_with_first(
                        _to_host({n: v for n, v in pool.items() if n not in _CHECKPOINT_OMIT}),
                        self.ck_pool[0][c] if k else None, prev_ck))
            # Primal-only forward: WindowPhysics always replays from step checkpoints during TL/AD,
            # so recording 30+ per-slot snapshots here only wastes GiB of GPU copies & allocations!
            tend, _recorded, carry = self._record_chunk(k, atm_c, scal_c, pool, dt, record_trajectory=False)
            for name, value in tend.items():
                if name not in out:
                    out[name] = cp.zeros(value.shape[:-1] + (ncol,), dtype=value.dtype)
                out[name][..., sl] = value
            if fast_gpu:
                self.carried[c] = _detach_views_gpu(carry)
                br = getattr(self, "_branch_recorder", None)
                if br is not None:
                    br.record_phase1_chunk(k, sl, ncol, _recorded["step_gfs_after"].fields)
                if self.runs_after_microphysics():
                    from woof.ad.gfs_v17.after_microphysics import ATMOSPHERE_READS
                    after = _recorded["step_gfs_after"].fields
                    self.after_atm[c] = {name: (after[name].copy() if isinstance(after[name], cp.ndarray) else after[name])
                                         for name in ATMOSPHERE_READS if name in after}
            else:
                self.carried[c] = _to_host(carry)
                br = getattr(self, "_branch_recorder", None)
                if br is not None:
                    br.record_phase1_chunk(k, sl, ncol, _recorded["step_gfs_after"].fields)
                if self.runs_after_microphysics():
                    # the atmosphere fields the host's step after the microphysics reads as phase one left them
                    from woof.ad.gfs_v17.after_microphysics import ATMOSPHERE_READS
                    after = _recorded["step_gfs_after"].fields
                    self.after_atm[c] = _to_host({name: after[name] for name in ATMOSPHERE_READS if name in after})
            del tend, _recorded, carry, pool, atm_c, scal_c
            release_card()
        self.peak_carried_bytes = max(self.peak_carried_bytes, nbytes(self.carried))
        if self.keep:
            if _fast_ckpt_enabled():
                if k == 0:
                    self._ck_seen_ids = set()
                    self.checkpoint_bytes = 0
                self.checkpoint_bytes += nbytes([self.ck_atm[k], self.ck_scal[k], self.ck_pool[k]], self._ck_seen_ids)
            else:
                self.checkpoint_bytes = nbytes([self.ck_atm, self.ck_scal, self.ck_pool])
        self.seconds["record"] += time.perf_counter() - t0
        return out

    # ---- the step after the microphysics, chunk by chunk
    def after_microphysics(self, k: int, surface: Mapping[str, Any], dt: float) -> None:
        """StepPhysicsOperator.after_microphysics over the chunks: the host's own method on each chunk's carried
        pool with the atmosphere fields phase one left; what it writes is carried to step ``k + 1``, and with
        ``keep`` its record is checkpointed on the host."""
        if not self.runs_after_microphysics():
            return
        cp = _cp()
        t0 = time.perf_counter()
        fast_gpu = self._single_chunk_gpu_fast()
        amp = self._after_mp()
        rw_fn = getattr(amp, "pool_read_write_names", None)
        rw_names = rw_fn() if (callable(rw_fn) and not fast_gpu) else None
        staged_carry: dict[int, Any] = {}
        staged_ck: list[Any] = []
        chunk_list = list(enumerate(column_chunks(self.ncol, self.chunk_cols)))
        # P1-08: Stage ALL chunks without mutating self.carried or popping self.after_atm; commit atomically!
        for c, sl in chunk_list:
            atm = _to_card(self.after_atm[c])
            cur_carry = self.carried[c]
            sfc = {name: _cols_of(cp.asarray(v), self.ncol, sl) for name, v in surface.items()}
            if rw_names is not None and isinstance(cur_carry, Mapping) and not any(
                isinstance(v, cp.ndarray) for v in cur_carry.values()
            ):
                read_set, write_set = rw_names
                needed = read_set | write_set
                sub_host = {name: val for name, val in cur_carry.items()
                            if (name in needed) or (not isinstance(val, np.ndarray))}
                pool = _to_card(sub_host)
                pool.update(atm)
                snap = amp.record(pool, sfc, kdt=int(k) + 1, dt=float(dt), keep=self.keep)
                for name in atm:
                    pool.pop(name, None)
                mutated = {name: val for name, val in pool.items()
                           if (name in write_set) or (name not in sub_host)}
                new_carry = dict(cur_carry)
                new_carry.update(_to_host(mutated))
                if self.keep:
                    staged_ck.append(_tree_to_host(snap))
                staged_carry[c] = new_carry
            else:
                # Copy GPU carry arrays before in-place mutation so chunk-1 failure leaves chunk-0 carry intact!
                if fast_gpu and isinstance(cur_carry, Mapping):
                    pool = {nm: (vv.copy() if isinstance(vv, cp.ndarray) else vv) for nm, vv in cur_carry.items()}
                else:
                    pool = _to_card(cur_carry)
                pool.update(atm)
                snap = amp.record(pool, sfc, kdt=int(k) + 1, dt=float(dt), keep=self.keep)
                for name in atm:
                    pool.pop(name, None)
                new_carry = _detach_views_gpu(pool) if fast_gpu else _to_host(pool)
                if self.keep:
                    staged_ck.append(_tree_to_host(snap))
                staged_carry[c] = new_carry
            del atm, pool, sfc, snap
            release_card()
        if self.keep:
            while len(self.ck_mp) <= k:
                self.ck_mp.append([])
            self.ck_mp[k] = staged_ck
        for c, new_c in staged_carry.items():
            self.carried[c] = new_c
            self.after_atm.pop(c, None)
        self.peak_carried_bytes = max(self.peak_carried_bytes, nbytes(self.carried))
        if _fast_ckpt_enabled():
            if self.keep:
                seen = getattr(self, "_ck_seen_ids", None)
                if seen is None:
                    seen = self._ck_seen_ids = set()
                self.checkpoint_bytes = getattr(self, "checkpoint_bytes", 0) + nbytes(self.ck_mp[k], seen)
        else:
            self.checkpoint_bytes = nbytes([self.ck_atm, self.ck_scal, self.ck_pool, self.ck_mp])
        self.seconds["record"] += time.perf_counter() - t0

    def after_microphysics_tl(self, k: int, dsurface, d_pool, dt: float):
        if not self.runs_after_microphysics():
            return d_pool
        cp = _cp()
        t0 = time.perf_counter()
        keep_gpu = self._single_chunk_gpu_fast()
        pools = d_pool if isinstance(d_pool, dict) else {}
        for c, sl in enumerate(column_chunks(self.ncol, self.chunk_cols)):
            snap = _tree_to_card(self.ck_mp[k][c])
            dp = _pool_to_card(pools.get(c))
            if dp is None:
                from woof.ad.gfs_v17.pool import DerivPool
                from woof.ad.gfs_v17.stabilize import HIGH_CANCELLATION_F64_FIELDS
                pol = getattr(self, "stabilize_policy", None)
                f64f = HIGH_CANCELLATION_F64_FIELDS if (pol is not None and pol.pool_f64_tracers) else None
                dp = DerivPool(snap["shapes"], f64_fields=f64f)
            ds = {name: _cols_of(cp.asarray(v), self.ncol, sl) for name, v in (dsurface or {}).items()}
            self._after_mp().tl(snap, dp, ds)
            pools[c] = _pool_to_host(dp, keep_on_gpu=keep_gpu)
            del snap, dp, ds
            release_card()
        self.seconds["tl"] += time.perf_counter() - t0
        return pools

    def after_microphysics_ad(self, k: int, a_pool, dt: float):
        if not self.runs_after_microphysics() or not isinstance(a_pool, dict):
            return None, a_pool
        cp = _cp()
        t0 = time.perf_counter()
        keep_gpu = self._single_chunk_gpu_fast()
        out: dict[str, Any] = {}
        for c, sl in enumerate(column_chunks(self.ncol, self.chunk_cols)):
            ap = _pool_to_card(a_pool.get(c))
            if ap is None:
                continue
            asfc = self._after_mp().ad(_tree_to_card(self.ck_mp[k][c]), ap)
            for name, value in asfc.items():
                if name not in out:
                    out[name] = cp.zeros(self.ncol, dtype=cp.float64)
                out[name][sl] = value
            a_pool[c] = _pool_to_host(ap, keep_on_gpu=keep_gpu)
            del ap, asfc
            release_card()
        self.seconds["ad"] += time.perf_counter() - t0
        return (out or None), a_pool

    def _replay(self, k: int, c: int, sl: slice, dt: float):
        """Re-record step ``k`` of chunk ``c`` from its checkpoint: the same inputs through the same forward."""
        cp = _cp()
        t0 = time.perf_counter()
        ncol = self.ncol
        full = (sl.start in (None, 0) and sl.stop == ncol and sl.step in (None, 1))
        if _fast_ckpt_enabled():
            atm_c = _to_card(_slice_host_cols(self.ck_atm[k], ncol, sl))
            scal_c = _to_card(_slice_host_cols(self.ck_scal[k], ncol, sl))
        else:
            atm_c = {n: _cols_of(cp_v, ncol, sl) for n, cp_v in _to_card(self.ck_atm[k]).items()}
            scal_c = {n: _cols_of(cp_v, ncol, sl) for n, cp_v in _to_card(self.ck_scal[k]).items()}
        if _fast_ckpt_enabled() and c in self._pool0_gpu and self.ck_pool and c < len(self.ck_pool[0]):
            first_host = self.ck_pool[0][c]
            base_gpu = self._pool0_gpu[c]
            pool = {}
            need_h2d = {}
            for name, val in self.ck_pool[k][c].items():
                if val is first_host.get(name) and name in base_gpu:
                    b = base_gpu[name]
                    pool[name] = b.copy() if isinstance(b, cp.ndarray) else b
                else:
                    need_h2d[name] = val
            if need_h2d:
                pool.update(_to_card(need_h2d))
        else:
            pool = _to_card(self.ck_pool[k][c])
        _tend, recorded, _carry = self._record_chunk(k, atm_c, scal_c, pool, dt, record_trajectory=True)
        del _tend, _carry
        self.seconds["replay"] += time.perf_counter() - t0
        return {name: {k: value} for name, value in recorded.items()}

    def _install(self, recorded: dict) -> None:
        for name, value in recorded.items():
            setattr(self, name, value)

    def tl_step(self, k: int, datm: dict, dscal: dict, d_pool, dt: float):
        cp = _cp()
        ncol = self.ncol
        pools = d_pool if isinstance(d_pool, dict) else {}
        release_card()   # the dynamics engine's blocks, before the physics replays
        out: dict[str, Any] = {}
        agg_counts: dict[str, dict[str, int]] = {}
        for c, sl in enumerate(column_chunks(ncol, self.chunk_cols)):
            self.chunk_slice = sl
            self._install(self._replay(k, c, sl, dt))
            t0 = time.perf_counter()
            datm_c = {n: _cols_of(v, ncol, sl) for n, v in datm.items()}
            dscal_c = {n: _cols_of(v, ncol, sl) for n, v in dscal.items()}
            dp_in = _pool_to_card(pools.get(c))
            if dp_in is None and getattr(self, "_radii_rec", None) is not None:
                dp_in = self.step_twins[k].pool()
            self._radii_tl(dp_in, datm_c, dscal_c)   # TEMPO's radii's tangent, where the radiation step reads it
            self._radii_rec = None
            self._zero_reset(dp_in)   # the host's reset at the step's start: those fields' derivatives start at 0
            dtend, dp = C.StepPhysicsOperator.tl_step(self, k, datm_c, dscal_c, dp_in, dt)
            for name, value in dtend.items():
                if name not in out:
                    out[name] = cp.zeros(value.shape[:-1] + (ncol,), dtype=value.dtype)
                out[name][..., sl] = value
            pools[c] = _pool_to_host(dp, keep_on_gpu=self._single_chunk_gpu_fast())
            self._install({name: {} for name in ("step_twins", "step_rad_twins", "step_rad_snaps", "step_mp_twins",
                                                 "step_atm", "step_scal", "step_gfs_after", "step_stab_weights")})
            del dtend, dp, datm_c, dscal_c
            release_card()
            for _s, _cnt in getattr(self, "last_slot_counts", {}).items():
                _dst = agg_counts.setdefault(_s, {"forward": 0, "recorded": 0, "tl": 0, "ad": 0})
                for _k, _v in _cnt.items():
                    _dst[_k] += int(_v)
            self.seconds["tl"] += time.perf_counter() - t0
        self.last_slot_counts = agg_counts
        return out, pools

    def ad_step(self, k: int, atend: dict, a_pool, dt: float):
        cp = _cp()
        ncol = self.ncol
        pools = a_pool if isinstance(a_pool, dict) else {}
        release_card()   # the dynamics engine's blocks, before the physics replays
        in_turn = not _large_card()   # a large card keeps every tape warm from chunk to chunk
        aatm: dict[str, Any] = {}
        ascal: dict[str, Any] = {}
        agg_counts: dict[str, dict[str, int]] = {}
        for c, sl in enumerate(column_chunks(ncol, self.chunk_cols)):
            self.chunk_slice = sl
            self._install(self._replay_for_reverse(k, c, sl, dt, in_turn))
            t0 = time.perf_counter()
            atend_c = {n: _cols_of(v, ncol, sl) for n, v in atend.items()}
            aa, asc, ap = C.StepPhysicsOperator.ad_step(self, k, atend_c, _pool_to_card(pools.get(c)), dt)
            if in_turn:
                self._drop_convection_tape()
            self._radii_ad(ap, aa, asc)   # the radiation's adjoint of TEMPO's radii, back to the column state
            self._radii_rec = None
            if in_turn:
                self._drop_radii_tape()
            self._zero_reset(ap)      # the transpose of the reset: nothing before it reaches the fields it sets
            for src, dst in ((aa, aatm), (asc, ascal)):
                for name, value in src.items():
                    if name not in dst:
                        dst[name] = cp.zeros(value.shape[:-1] + (ncol,), dtype=value.dtype)
                    dst[name][..., sl] = value
            pools[c] = _pool_to_host(ap, keep_on_gpu=self._single_chunk_gpu_fast())
            self._install({name: {} for name in ("step_twins", "step_rad_twins", "step_rad_snaps", "step_mp_twins",
                                                 "step_atm", "step_scal", "step_gfs_after", "step_stab_weights")})
            del aa, asc, ap, atend_c
            # Only purge per-chunk scratch tapes when free VRAM headroom is tight (< 12 GiB);
            # on 96 GiB cards keeping tapes warm across chunks eliminates huge cudaMalloc/cudaFree churn!
            if _device_free_bytes() < 12 * 1024**3:
                for _tw in getattr(self, "_shared_twins", {}).values():
                    for _attr in ("_twin", "_twin_fast"):
                        _inner = getattr(_tw, _attr, None)
                        if _inner is not None and hasattr(_inner, "_tape_nodes"):
                            _inner._tape_nodes = _inner._tape_adj = None
                            _inner._tape_cap = 0
                        if _inner is not None and hasattr(_inner, "_ws_ad"):
                            _inner._ws_ad = None
                try:
                    from woof.ad.gfsv17_drag_photochem import drag_fast as _df
                    for _tname in ("_TAPE_NGW", "_TAPE_PSL", "_TAPE_F32"):
                        _t = getattr(_df, _tname, None)
                        if _t is not None and hasattr(_t, "nodes"):
                            _t.nodes = None
                            _t.capacity = 0
                except Exception:
                    pass
                try:
                    from woof.ad.gfsv17 import surface as _sf
                    _sf._SHARED_TAPES.clear()
                    _sf._SHARED_WORK.clear()
                except Exception:
                    pass
                release_card()
            for _s, _cnt in getattr(self, "last_slot_counts", {}).items():
                _dst = agg_counts.setdefault(_s, {"forward": 0, "recorded": 0, "tl": 0, "ad": 0})
                for _k, _v in _cnt.items():
                    _dst[_k] += int(_v)
            self.seconds["ad"] += time.perf_counter() - t0
        self.last_slot_counts = agg_counts
        return aatm, ascal, pools

    def tl_step_many(self, k: int, datms: list[dict], dscals: list[dict], d_pools: list[Any], dt: float):
        """Run ``tl_step`` for several tangent directions while replaying each chunk's physics forward ONCE.

        Outputs are assembled on the host (float64) so peak card memory matches a single direction.
        Singleton delegates directly to ``tl_step`` for exact parity.
        """
        n = len(datms)
        if n == 0:
            return [], []
        if n == 1:
            dtend, dp = self.tl_step(k, datms[0], dscals[0], d_pools[0], dt)
            return [dtend], [dp]
        cp = _cp()
        ncol = self.ncol
        seen_ids: set[int] = set()
        pools_list = []
        for p in d_pools:
            if isinstance(p, dict):
                if id(p) in seen_ids:
                    pools_list.append(dict(p))
                else:
                    seen_ids.add(id(p))
                    pools_list.append(p)
            else:
                pools_list.append({})
        outs: list[dict[str, np.ndarray]] = [{} for _ in range(n)]
        release_card()
        for c, sl in enumerate(column_chunks(ncol, self.chunk_cols)):
            self.chunk_slice = sl
            self._install(self._replay(k, c, sl, dt))
            try:
                for lane in range(n):
                    t0 = time.perf_counter()
                    # Slice on the host first so only the chunk (never the whole mesh) is uploaded per lane;
                    # pop chunk c's old host pool before allocating its replacement so old/new never coexist.
                    datm_c = {nm: cp.asarray(_cols_of(v, ncol, sl), dtype=cp.float64) for nm, v in datms[lane].items()}
                    dscal_c = {nm: cp.asarray(_cols_of(v, ncol, sl), dtype=cp.float64) for nm, v in dscals[lane].items()}
                    old_pool = pools_list[lane].pop(c, None)
                    dp_in = _pool_to_card(old_pool)
                    del old_pool
                    if dp_in is None and getattr(self, "_radii_rec", None) is not None:
                        dp_in = self.step_twins[k].pool()
                    self._radii_tl(dp_in, datm_c, dscal_c)
                    self._zero_reset(dp_in)
                    dtend, dp = C.StepPhysicsOperator.tl_step(self, k, datm_c, dscal_c, dp_in, dt)
                    dst = outs[lane]
                    for nm, value in dtend.items():
                        val_h = cp.asnumpy(value).astype(np.float64, copy=False) if isinstance(value, cp.ndarray) else np.asarray(value, np.float64)
                        if nm not in dst:
                            dst[nm] = np.zeros(val_h.shape[:-1] + (ncol,), dtype=np.float64)
                        dst[nm][..., sl] = val_h
                    pools_list[lane][c] = _pool_to_host(dp)
                    del dtend, dp, datm_c, dscal_c
                    self.seconds["tl"] += time.perf_counter() - t0
            finally:
                self._radii_rec = None
                self._install({nm: {} for nm in ("step_twins", "step_rad_twins", "step_rad_snaps", "step_mp_twins",
                                                 "step_atm", "step_scal", "step_gfs_after")})
                release_card()
        return outs, pools_list

    def ad_step_many(self, k: int, atends: list[dict], a_pools: list[Any], dt: float):
        """Run ``ad_step`` for several reverse seeds while replaying each chunk's physics forward ONCE.

        Each seed uses private cotangent arrays and private chunk pools; outputs are assembled on the host
        (float64) so peak card memory stays near a single seed. Singleton delegates directly to ``ad_step``.
        """
        n = len(atends)
        if n == 0:
            return [], [], []
        if n == 1:
            aa, asc, ap = self.ad_step(k, atends[0], a_pools[0], dt)
            return [aa], [asc], [ap]
        cp = _cp()
        ncol = self.ncol
        seen_ids: set[int] = set()
        pools_list = []
        for p in a_pools:
            if isinstance(p, dict):
                if id(p) in seen_ids:
                    pools_list.append(dict(p))
                else:
                    seen_ids.add(id(p))
                    pools_list.append(p)
            else:
                pools_list.append({})
        aatms: list[dict[str, np.ndarray]] = [{} for _ in range(n)]
        ascals: list[dict[str, np.ndarray]] = [{} for _ in range(n)]
        release_card()
        in_turn = not _large_card()
        for c, sl in enumerate(column_chunks(ncol, self.chunk_cols)):
            self.chunk_slice = sl
            self._install(self._replay_for_reverse(k, c, sl, dt, in_turn))
            try:
                for lane in range(n):
                    t0 = time.perf_counter()
                    # Slice on the host first so only the chunk (never the whole mesh) is uploaded per lane;
                    # pop chunk c's old host pool before allocating its replacement so old/new never coexist.
                    atend_c = {nm: cp.asarray(_cols_of(v, ncol, sl), dtype=cp.float64).copy()
                               for nm, v in atends[lane].items()}
                    old_pool = pools_list[lane].pop(c, None)
                    ap_in = _pool_to_card(old_pool)
                    del old_pool
                    aa, asc, ap = C.StepPhysicsOperator.ad_step(self, k, atend_c, ap_in, dt)
                    del ap_in
                    if in_turn:
                        self._drop_convection_tape()
                    self._radii_ad(ap, aa, asc)
                    if in_turn:
                        self._drop_radii_tape()
                    self._zero_reset(ap)
                    for src, dst in ((aa, aatms[lane]), (asc, ascals[lane])):
                        for nm, value in src.items():
                            val_h = cp.asnumpy(value).astype(np.float64, copy=False) if isinstance(value, cp.ndarray) else np.asarray(value, np.float64)
                            if nm not in dst:
                                dst[nm] = np.zeros(val_h.shape[:-1] + (ncol,), dtype=np.float64)
                            dst[nm][..., sl] = val_h
                    pools_list[lane][c] = _pool_to_host(ap)
                    del aa, asc, ap, atend_c
                    self.seconds["ad"] += time.perf_counter() - t0
            finally:
                self._radii_rec = None
                self._install({nm: {} for nm in ("step_twins", "step_rad_twins", "step_rad_snaps", "step_mp_twins",
                                                 "step_atm", "step_scal", "step_gfs_after")})
                release_card()
        return aatms, ascals, pools_list

    def after_microphysics_ad_many(self, k: int, a_pools: list[Any], dt: float):
        """Run ``after_microphysics_ad`` for several seeds while loading each chunk's snapshot once."""
        n = len(a_pools)
        if n == 0:
            return [], []
        if n == 1:
            sfc, ap = self.after_microphysics_ad(k, a_pools[0], dt)
            return [sfc], [ap]
        if not self.runs_after_microphysics():
            return [None] * n, list(a_pools)
        cp = _cp()
        t0 = time.perf_counter()
        outs: list[dict[str, np.ndarray]] = [{} for _ in range(n)]
        pools_list = list(a_pools)
        for c, sl in enumerate(column_chunks(self.ncol, self.chunk_cols)):
            need = [lane for lane in range(n) if isinstance(pools_list[lane], dict) and pools_list[lane].get(c) is not None]
            if not need:
                continue
            snap = _tree_to_card(self.ck_mp[k][c])
            try:
                for lane in need:
                    ap = _pool_to_card(pools_list[lane].get(c))
                    asfc = self._after_mp().ad(snap, ap)
                    dst = outs[lane]
                    for nm, value in asfc.items():
                        val_h = cp.asnumpy(value).astype(np.float64, copy=False) if isinstance(value, cp.ndarray) else np.asarray(value, np.float64)
                        if nm not in dst:
                            dst[nm] = np.zeros(self.ncol, dtype=np.float64)
                        dst[nm][sl] = val_h
                    pools_list[lane][c] = _pool_to_host(ap)
                    del ap, asfc
            finally:
                del snap
                release_card()
        self.seconds["ad"] += time.perf_counter() - t0
        return [(o or None) for o in outs], pools_list


def _gives_back_pinned_tape(reverse):
    """A reverse of the window that gives back, when the outermost reverse ends (returns or raises), the pinned host
    slabs its tapes spilled into (compiled.tape.release_pinned_pool), so no later forward of the window (the check's
    comparison forwards, a nudged start) runs beside them. Within a reverse the slabs are reused from step to step as
    before; the next reverse pins its own again. The largest bytes given back at one release are kept in the
    window's ``pinned_released_bytes``.
    THE BREAKAGE THIS PREVENTS (60 km param-grad, 1 step, a 96 GB card on a host of 63,760 MiB, 18 Dec 2026): about
    25 GB of the reverse's tape stayed pinned after the reverse had ended; the check's first comparison forward added
    its anonymous memory on top and the kernel ended the run (anon-rss 36,394,404 kB, shmem-rss 25,708,128 kB)."""
    import functools

    @functools.wraps(reverse)
    def run(self, *args, **kwargs):
        depth = self.__dict__.get("_reverse_depth", 0)
        self._reverse_depth = depth + 1
        try:
            return reverse(self, *args, **kwargs)
        finally:
            self._reverse_depth = depth
            if depth == 0:
                from .compiled import tape as T
                dropped = T.release_pinned_pool()
                self.pinned_released_bytes = max(int(self.__dict__.get("pinned_released_bytes", 0)), dropped)
    return run


class Window(C.CoupledGfsV17Adjoint):
    """The coupled window with checkpointed, chunked physics, plus a plain forward from a nudged start."""

    def __init__(self, dycore, phys_geom, prep_geom, scalar_names, physics_op: WindowPhysics, *, dt: float,
                 prec: str = "f32", grad_precision: str | None = None, stabilize_policy=None):
        super().__init__(
            dycore, phys_geom, prep_geom, scalar_names, physics_op,
            dt=dt, prec=prec, grad_precision=grad_precision, stabilize_policy=stabilize_policy,
        )
        from .compiled import engine as E
        self.x0 = E.snapshot_dycore_state(dycore)

    #: the dynamics' reverse keeps its step tape on the card up to this many bytes and the rest on the host (None:
    #: the coupled step's own 24 GiB); the door sets it from the card's free memory
    ad_tape_bytes: int | None = None
    #: with a folder: the dynamics' reverse keeps its step's intermediates on the host, those of 4 MiB and up in
    #: files under this folder (the compiled engine's offload), so a 60 km step's reverse fits a 32 GB card
    ad_offload_dir: str | None = None
    #: set only around the dynamics' own reverse: the offload keeps the inputs the dynamics' gather rules read, and
    #: the preparation's rules (prep and phase two) read others. THE BREAKAGE THIS PREVENTS: phase two's reverse
    #: stopped on KeyError 14 (an argument the offload had not kept) at 60 km.
    _offload_now: bool = False
    #: with host offload: the preparation's reverse (the hand-over from the dycore state to the column state) keeps
    #: its step on the host too. THE BREAKAGE THIS PREVENTS: at 60 km on a 32 GB card the dynamics' reverse fitted
    #: (16 GB held) and the preparation's reverse, with its tape on the card, then ran out of it in
    #: reconstruct_winds_v841_f32 (3.5 GB more beside 31.1 GB held).
    ad_offload_prep: bool = False
    #: the free card memory (bytes) each step's dynamics reverse is priced to need over the suite's tables and the
    #: thread stacks (the door sets it from its price: gfs_v17_door.dynamics_free_bytes); before each dynamics
    #: reverse the window gives back what the physics left warm on the card until that much is free
    #: (physics_trim_floor). None: the window's own floor alone.
    ad_dynamics_bytes: int | None = None
    #: with host offload: each step's dynamics is reversed in parts that fit the card, one forward of the dynamics a
    #: part (compiled.step_parts), and goes to the host and to files only where the card has no room for a part
    ad_in_parts: bool = True
    ad_parts_taken: int | None = None   # the last step's

    def _card_room(self) -> int:
        """Card memory (bytes) free beside what a dynamics reverse itself needs (:attr:`ad_dynamics_bytes`)."""
        cp = _cp()
        release_card()
        free = int(cp.cuda.runtime.memGetInfo()[0]) + int(cp.get_default_memory_pool().free_bytes())
        return free - (int(self.ad_dynamics_bytes) if self.ad_dynamics_bytes else free // 2)

    def _dynamics_in_parts(self, k: int, xbar, ext_dev: dict, diabatic, dyn_words: dict, restore, host, zeros):
        """The dynamics' reverse of step ``k`` in parts: (the adjoint of the state before it, of the tendencies, of the
        lagged heating), or None where the card has no room for a part: the caller then keeps the step on the host.
        The numbers are those of the step kept whole: the same operations, reversed once each in the same order."""
        cp = _cp()
        from .compiled import engine as E
        from .compiled.dycore import PROG_KEYS
        from .compiled.step_parts import split
        steps = self.__dict__.setdefault("_measured_steps", {})
        self._offload_now = True
        try:
            eng = self._new_ad_engine()
        finally:
            self._offload_now = False
        with eng:
            self._mark_static(eng)
            eng.begin_parts()

            def forward(part, measured=None):
                restore()
                eng.rewind(part, measured)
                arrs = E.dycore_state_arrays(self.dycore, include_saved=False)
                held = (eng.protect_state(arrs), eng.protect_state(ext_dev),
                        eng.protect_state({"d": diabatic})["d"] if diabatic is not None else None)
                with E.observing(self.dycore, self.obs_cache, eng):
                    eng.active = True
                    self.dycore.atmosphere.saved = self.dycore._rebuild_saved_diagnostics()
                    self._pin_start(k)
                    self._run_dynamics_step_with_ext(ext_dev, self.obs_cache, **dyn_words)
                    eng.active = False
                return {key: a.shape for key, a in arrs.items()}, held, eng.parts.finish()

            def plan(measured):
                parts = split(measured, room)
                return parts if max(n for _lo, _hi, n in parts) <= room else None

            kind = diabatic is not None   # the first step has no lagged heating, so it is another list of operations
            if kind not in steps:
                forward(None)
                steps[kind] = eng.parts.measured
            room = self._card_room()
            parts = plan(steps[kind])
            if parts is None:
                return None
            eng.keep_on_card(max(n for _lo, _hi, n in parts))
            shapes, held, same = forward(parts[0][:2], steps[kind])
            if not same:   # not the step that was measured: this one is
                forward(None)
                steps[kind] = eng.parts.measured
                parts = plan(steps[kind])
                if parts is None:
                    return None
                eng._tape_arena = None
                eng.keep_on_card(max(n for _lo, _hi, n in parts))
                shapes, held, same = forward(parts[0][:2], steps[kind])
            for i, (lo, hi, _n) in enumerate(parts):
                if i:
                    shapes, held, same = forward((lo, hi), steps[kind])
                if not same:
                    raise RuntimeError(f"gfs_v17 dynamics reverse, step {k}: the forward of part {i + 1} of "
                                       f"{len(parts)} is not the step that was measured (operation "
                                       f"{eng.parts.differs[0]}, {eng.parts.differs[1]}), so its gradients would go to "
                                       "other arrays")
                if not i:
                    out = E.dycore_state_arrays(self.dycore, include_saved=True)
                    for key in PROG_KEYS:
                        if key in out:
                            eng.add_grad(out[key], cp.asarray(xbar[key]))
                    del out
                eng.reverse_all()
            state_h, ext_h, diab_h = held

            def got(handle, shape):
                g = eng.grad_view(handle, create=False)
                return host(g) if g is not None else zeros(shape)
            xbar_dyn = {key: got(state_h[key], shapes[key]) for key in PROG_KEYS}
            atend = {C.EXT_TO_TEND_KEY[f]: got(ext_h[f], a.shape) for f, a in ext_dev.items()}
            g = eng.grad_view(diab_h, create=False) if diab_h is not None else None
            a_rate = host(g) if g is not None else None
            memlog(f"step {k}: after the dynamics reverse in {len(parts)} parts of at most "
                   f"{max(n for _lo, _hi, n in parts) / 2**20:,.0f} MiB", eng)
            self.ad_parts_taken = len(parts)
        return xbar_dyn, atend, a_rate

    def _trim_physics_card(self, floor_bytes: int, *, force: bool = False,
                           emergency_bytes: int = 4 * 1024**3) -> bool:
        """Give back what the physics keeps warm on the card between its phases (the twins' tapes and workspaces,
        the surface and drag tapes, the scratch arenas, the radii twin's slabs; its compiled modules and loaded
        tables stay) when less than ``floor_bytes`` is free, or always with ``force``; then, while less than
        ``emergency_bytes`` (at least 4 GiB) is still free, the physics' twins, bindings and radiation caches too,
        which its next replay builds again. True when it trimmed."""
        import gc as _gc
        cp = _cp()
        if not force and _device_free_bytes() >= int(floor_bytes):
            return False
        try:
            from woof.hex.ad.livetape import kernels as _ltk
            _ltk._S2S_SCRATCH.clear()
        except Exception:
            pass
        try:
            from woof.core import column_scratch as _cs
            if hasattr(_cs, "_ARENA") and isinstance(_cs._ARENA, dict):
                _cs._ARENA.clear()
        except Exception:
            pass
        try:
            from woof.ad.gfsv17_drag_photochem import drag_fast as _df
            if hasattr(_df, "release_scratch_tapes"):
                _df.release_scratch_tapes(current_only=True)
        except Exception:
            pass
        try:
            from woof.ad.gfsv17_drag_photochem import drag_fast as _df
            # the drag's module tapes, which WindowPhysics.ad_step gives back only below 12 GiB free
            for _tname in ("_TAPE_NGW", "_TAPE_PSL", "_TAPE_F32"):
                _t = getattr(_df, _tname, None)
                if _t is not None and hasattr(_t, "nodes"):
                    _t.nodes = None
                    _t.capacity = 0
        except Exception:
            pass
        try:
            from woof.ad.gfsv17 import surface as _sf
            _sf._SHARED_TAPES.clear()
            _sf._SHARED_WORK.clear()
        except Exception:
            pass
        # Release large transient tape/workspace buffers across ALL cached widths inside shared twins
        # WITHOUT destroying compiled modules / loaded tables!
        for _tw in list((getattr(self.physics_op, "_shared_twins", None) or {}).values()):
            _inners = [getattr(_tw, _attr, None) for _attr in ("_twin", "_twin_fast", "_tl", "_ad")]
            _tcache = getattr(_tw, "_twin_cache", None)
            if isinstance(_tcache, dict):
                _inners.extend(_tcache.values())
                # Clear multi-width caches owning large tapes/arenas/stacks (surface, SAMF, CNVC90)
                # P1-07: NEVER overwrite a callable method such as SamfChainSlotTwin._twin()!
                if any(hasattr(_x, "tape") or hasattr(_x, "_tape_nodes") or hasattr(_x, "arena") or hasattr(_x, "vstack")
                       for _x in _tcache.values()):
                    _tcache.clear()
                    for _attr in ("_twin", "_tl", "_ad"):
                        if hasattr(_tw, _attr) and not callable(getattr(_tw, _attr, None)):
                            setattr(_tw, _attr, None)
            for _inner in _inners:
                if _inner is None or callable(_inner):
                    continue
                if hasattr(_inner, "_tape_nodes"):
                    _inner._tape_nodes = _inner._tape_adj = None
                    _inner._tape_cap = 0
                # UgwpAdFastTwin lazy GPU workspaces (~11.62 GB at 60 km!), and the reverse's own (_ws_ad)
                for _ws_attr in ("_ws_tl", "_ws_ngw", "_ws_psl", "_ws_ad"):
                    if hasattr(_inner, _ws_attr):
                        setattr(_inner, _ws_attr, None)
                if hasattr(_inner, "tape") and not callable(getattr(_tw, "_twin", None)):
                    _tw._twin = None
        _rtw = getattr(self.physics_op, "_radii_tw", None)
        if _rtw is not None:
            for _attr in RADII_BUFFERS:
                if hasattr(_rtw, _attr):
                    try:
                        setattr(_rtw, _attr, None)
                    except Exception:
                        pass
            for _cattr in ("_work_cap", "_states_cap", "_slab_cap"):
                if hasattr(_rtw, _cattr):
                    try:
                        setattr(_rtw, _cattr, 0)
                    except Exception:
                        pass
        _gc.collect()
        cp.get_default_memory_pool().free_all_blocks()
        # Emergency fallback ONLY while free VRAM is still below emergency_bytes (at least 4 GiB)
        if _device_free_bytes() < max(4 * 1024**3, int(emergency_bytes)):
            if isinstance(getattr(self.physics_op, "_shared_twins", None), dict):
                self.physics_op._shared_twins.clear()
            if isinstance(getattr(self.physics_op, "_bindings_cache", None), dict):
                self.physics_op._bindings_cache.clear()
            try:
                from woof.ad.gfs_v17.radiation import slots as _rad_slots_mod
                if hasattr(_rad_slots_mod, "_TWIN_CACHE"):
                    _rad_slots_mod._TWIN_CACHE.clear()
            except Exception:
                pass
            try:
                from woof.ad.gfs_v17.radiation import step as _rad_step_mod
                if hasattr(_rad_step_mod, "clear_caches"):
                    _rad_step_mod.clear_caches()
            except Exception:
                pass
            _gc.collect()
            cp.get_default_memory_pool().free_all_blocks()
        return True

    def use_start_diagnostics(self) -> None:
        """Start the window from the diagnostics its start was loaded with, as the forecast's first step does:
        the recorded forward and its replays read exactly those (:meth:`_pin_start`), and a nudged forward reads
        its own rebuild moved by the same amount the loaded ones differ from the recorded start's rebuild, so
        recorded and nudged forwards are one function of the start."""
        cp = _cp()
        from .compiled import engine as E
        E.restore_dycore_state(self.dycore, self.x0, rebuild_saved=True)
        sv = self.dycore.atmosphere.saved
        self.start_offset = {}
        for key in E.SAVED_KEYS:
            rebuilt = cp.asnumpy(getattr(sv, key)).astype(np.float64)
            loaded = np.asarray(self.x0[f"saved.{key}"], np.float64).reshape(rebuilt.shape)
            self.start_offset[key] = loaded - rebuilt     # binary64: exact, so start + offset is the loaded word
        self.start_saved = self.x0
        self._pin_start(0)

    def _offset_start(self) -> None:
        """A nudged start's rebuilt diagnostics moved by :attr:`start_offset` (see :meth:`use_start_diagnostics`)."""
        offset = getattr(self, "start_offset", None)
        if not offset:
            return
        cp = _cp()
        sv = self.dycore.atmosphere.saved
        for key, value in offset.items():
            cur = getattr(sv, key)
            cur[...] = (cur.astype(cp.float64) + cp.asarray(value, dtype=cp.float64)).astype(cur.dtype)

    def _watch(self, eng):
        """Collect, over every derivative engine of the window, the kernels it had no rule for and the pointer
        tables it did not follow (:attr:`unruled_kernels`, :attr:`unfollowed_tables`): what the step's derivative
        does not carry, by name. THE BREAKAGE THIS PREVENTS: a kernel with no rule, or a pointer table the engine
        did not follow, dropped its part of the derivative from the tangent and the adjoint alike, so they agreed
        with each other and the door said nothing (the species tendencies at the coupling, 1 Dec)."""
        seen = self.__dict__.setdefault("unruled_kernels", set())
        tables = self.__dict__.setdefault("unfollowed_tables", set())

        class _Names(list):
            def append(self, name):
                seen.add(name)
                list.append(self, name)
        eng.unhandled_kernels = _Names(eng.unhandled_kernels)
        seen.update(eng.unhandled_kernels)
        eng.unfollowed_pointer_tables = tables
        return eng

    def _new_ad_engine(self):
        return self._watch(self._make_ad_engine())

    def _make_ad_engine(self):
        cp = _cp()
        release_card()
        offload = bool(self.ad_offload_dir) and self._offload_now
        if self.ad_tape_bytes is None and not offload:
            return super()._new_ad_engine()
        from .compiled import engine as E
        m = self.dycore.atmosphere.mesh
        tape = int(self.ad_tape_bytes) if self.ad_tape_bytes is not None else 24 * 1024**3
        words = ({"offload_intermediates": True, "offload_dir": str(self.ad_offload_dir), "offload_inputs": True}
                 if offload else {"max_vram_bytes": tape})
        if getattr(self, "_mesh_cache", None) is None:
            from .compiled.kernels import mpas_v841_fast_gather as _fg
            self._mesh_cache = _fg.MeshTransposeCache()
        return E.NativeCompiledAdjointEngine(
            mesh_cache=self._mesh_cache, grad_precision=self.grad_precision,
            use_fast_gather=True, cells_on_edge=m.cells_on_edge,
            edges_on_cell=m.edges_on_cell, n_edges_on_cell=m.n_edges_on_cell, max_edges=int(m.edges_on_cell.shape[1]),
            edges_on_vertex=m.edges_on_vertex, vertex_degree=int(m.edges_on_vertex.shape[1]), precision=self.prec,
            pointer_tables=True, **words)

    def _new_tl_engine(self):
        release_card()
        return self._watch(super()._new_tl_engine())

    @_gives_back_pinned_tape
    def run_ad(self, xbar_N: Mapping[str, Any]) -> dict[str, Any]:
        """CoupledGfsV17Adjoint.run_ad, the same three reverses in the same order, with the adjoint state, the
        tendencies' adjoint and the prep's result kept on the host between them (binary64), so the card holds one
        reverse at a time. THE BREAKAGE THIS PREVENTS: at 60 km the dynamics' reverse ran out of a 32 GB card with
        the binary64 adjoint state of the whole mesh held on it three times over (1 Dec)."""
        cp = _cp()
        from .compiled import engine as E
        from .compiled.dycore import PROG_KEYS
        fast_ckpt = _fast_ckpt_enabled()
        keep_ad_gpu = fast_ckpt and _large_card()
        if keep_ad_gpu:
            host = lambda a: cp.asarray(a, dtype=cp.float64).copy()
            zeros_like_buf = lambda shp: cp.zeros(shp, dtype=cp.float64)
            xbar = {k: cp.asarray(xbar_N[k], dtype=cp.float64).copy() for k in PROG_KEYS}
        else:
            host = lambda a: cp.asnumpy(a).astype(np.float64, copy=False)
            zeros_like_buf = lambda shp: np.zeros(shp, dtype=np.float64)
            xbar = {k: np.asarray(cp.asnumpy(xbar_N[k]) if isinstance(xbar_N[k], cp.ndarray) else xbar_N[k],
                                  dtype=np.float64).copy() for k in PROG_KEYS}
        restore_fn = _fast_restore_dycore_state if fast_ckpt else E.restore_dycore_state
        a_pool = self._pool_seed()
        a_rate = None
        phase2 = getattr(self, "phase2", None)
        lagged_in = getattr(self, "lagged_in", [])
        _total_vram = int(cp.cuda.runtime.memGetInfo()[1])
        # Gate VRAM trimming on actual FREE device headroom (measured on live 60 km 96 GiB runs:
        # dynamics taped forward needs +39.4 GiB peak, so require 50% / >=48 GiB free on 96 GiB cards
        # before launching dynamics, capped at 60% on smaller cards!).
        _min_free_headroom = physics_trim_floor(_total_vram)
        # before each dynamics reverse: at least the room the door prices that phase at (physics_trim_floor)
        _dyn_floor = physics_trim_floor(_total_vram, self.ad_dynamics_bytes)

        def _trim_physics_vram(force: bool = False, floor: int | None = None) -> None:
            if floor is None:
                self._trim_physics_card(_min_free_headroom, force=force)
            else:
                self._trim_physics_card(floor, force=force, emergency_bytes=floor)

        self.ad_telemetry = []
        _do_tel = bool(getattr(self, "stabilize_policy", None) is not None and self.stabilize_policy.telemetry)
        # Trim forward physics twin scratch BEFORE step k=N-1 phase2_ad runs!
        _trim_physics_vram()
        for k in reversed(range(self.nsteps)):
            # (0) the step after the microphysics, then phase two (TEMPO), reversed, when the step has them: the
            # pool's adjoint of what step k+1's land surface read -> TEMPO's surface adjoints; the adjoint after
            # phase two, those and the adjoint of the lagged heating it made -> the adjoint of the post-dynamics state
            if phase2 is not None:
                a_surface, a_pool = self.physics_op.after_microphysics_ad(k, a_pool, self.dt)
                mid = self._phase2_ad(k, xbar, a_rate, a_surface)
                del a_surface
                xbar = mid if keep_ad_gpu else {key: host(v) for key, v in mid.items()}
                del mid
                if hasattr(getattr(phase2, "tw", None), "release"):
                    phase2.tw.release()
                release_card()
            # what the physics' reverse of step k + 1 left warm goes before this step's dynamics reverse needs the room
            _trim_physics_vram(floor=_dyn_floor)
            memlog(f"step {k}: before the dynamics reverse")
            # (1) the dynamics and external tendency reverse (with the lagged heating the step took)
            restore_fn(self.dycore, self.state_snaps[k], rebuild_saved=True, skip_saved=True) if fast_ckpt else restore_fn(self.dycore, self.state_snaps[k], rebuild_saved=True)
            if fast_ckpt:
                ext_dev = _to_card({f: (h if h.dtype == np.float32 else h.astype(np.float32, copy=False))
                                    for f, h in self.ext_tables[k].items()})
            else:
                ext_dev = {f: cp.asarray(h, dtype=cp.float32) for f, h in self.ext_tables[k].items()}
            diabatic = lagged_in[k] if k < len(lagged_in) else None
            dyn_words = {"diabatic": diabatic} if phase2 is not None else {}
            # P1-07: On OOM, close the failed engine completely (discarding both tape & _offload_ops!),
            # force physics VRAM trim, restore step state, and retry once with a brand-new engine!
            in_parts = None
            if self.ad_offload_dir and self.ad_in_parts:
                restore = (lambda: restore_fn(self.dycore, self.state_snaps[k], rebuild_saved=True, skip_saved=True)
                           if fast_ckpt else restore_fn(self.dycore, self.state_snaps[k], rebuild_saved=True))
                try:
                    in_parts = self._dynamics_in_parts(k, xbar, ext_dev, diabatic, dyn_words, restore, host,
                                                       zeros_like_buf)
                except cp.cuda.memory.OutOfMemoryError:
                    pass
                if in_parts is None:
                    print(f"gfs_v17 reverse, step {k}: the card has no room for the dynamics in parts; this step is kept "
                          f"on the host and in files under {self.ad_offload_dir}", flush=True)
                    _trim_physics_vram(force=True)
                    restore()
                else:
                    xbar_dyn, atend, a_rate = in_parts
            in_arrs = out_arrs = None
            for _attempt in range(2 if in_parts is None else 0):
                self._offload_now = True
                try:
                    eng_d = self._new_ad_engine()
                finally:
                    self._offload_now = False
                _oom_retry = False
                with eng_d:
                    self._mark_static(eng_d)
                    in_arrs = E.dycore_state_arrays(self.dycore, include_saved=False)
                    in_handles = eng_d.protect_state(in_arrs)
                    ext_handles = eng_d.protect_state(ext_dev)
                    diab_handle = eng_d.protect_state({"d": diabatic})["d"] if diabatic is not None else None
                    with E.observing(self.dycore, self.obs_cache, eng_d):
                        eng_d.active = True
                        self.dycore.atmosphere.saved = self.dycore._rebuild_saved_diagnostics()
                        self._pin_start(k)
                        try:
                            self._run_dynamics_step_with_ext(ext_dev, self.obs_cache, **dyn_words)
                        except cp.cuda.memory.OutOfMemoryError:
                            eng_d.active = False
                            if _attempt == 0:
                                _oom_retry = True
                            else:
                                memlog(f"step {k}: OUT OF MEMORY in the dynamics taped forward (after trim retry)", eng_d)
                                raise
                        else:
                            eng_d.active = False
                    if not _oom_retry:
                        memlog(f"step {k}: after the dynamics taped forward", eng_d)
                        out_arrs = E.dycore_state_arrays(self.dycore, include_saved=True)
                        for key in PROG_KEYS:
                            if key in out_arrs:
                                eng_d.add_grad(out_arrs[key], cp.asarray(xbar[key]))
                        eng_d.reverse_all()
                        xbar_dyn = {}
                        for key in PROG_KEYS:
                            g = eng_d.grad_view(in_handles[key], create=False)
                            xbar_dyn[key] = host(g) if g is not None else zeros_like_buf(in_arrs[key].shape)
                        atend = {}
                        for f, ext_arr in ext_dev.items():
                            g = eng_d.grad_view(ext_handles[f], create=False)
                            atend[C.EXT_TO_TEND_KEY[f]] = host(g) if g is not None else zeros_like_buf(ext_arr.shape)
                        a_rate = None
                        if diab_handle is not None:
                            g = eng_d.grad_view(diab_handle, create=False)
                            a_rate = host(g) if g is not None else None
                if not _oom_retry:
                    break
                del eng_d, in_arrs
                _trim_physics_vram(force=True)
                restore_fn(self.dycore, self.state_snaps[k], rebuild_saved=True, skip_saved=True) if fast_ckpt else restore_fn(self.dycore, self.state_snaps[k], rebuild_saved=True)
            del ext_dev, in_arrs, out_arrs
            try:
                from .compiled.kernels import mpas_dycore_ad as _mda
                _mda.clear_tape_pool()
            except Exception:
                pass
            release_card(min_free_bytes=_min_free_headroom)
            memlog(f"step {k}: after the dynamics reverse")
            # (2) the physics reverse (column chunks; each chunk's slice goes to the card)
            aatm, ascal, a_pool = self.physics_op.ad_step(k, atend, a_pool, self.dt)
            del atend
            _trim_physics_vram()
            memlog(f"step {k}: after the physics reverse")
            # (3) the prep reverse
            restore_fn(self.dycore, self.state_snaps[k], rebuild_saved=True, skip_saved=True) if fast_ckpt else restore_fn(self.dycore, self.state_snaps[k], rebuild_saved=True)
            self._offload_now = bool(self.ad_offload_prep)
            try:
                eng_p = self._new_ad_engine()
            finally:
                self._offload_now = False
            if self.ad_offload_prep and self.ad_in_parts and self.ad_dynamics_bytes:
                eng_p.keep_on_card(min(self._card_room(), int(self.ad_dynamics_bytes)))
            with eng_p:
                self._mark_static(eng_p)
                in_arrs = E.dycore_state_arrays(self.dycore, include_saved=False)
                in_handles = eng_p.protect_state(in_arrs)
                with E.observing(self.dycore, self.obs_cache, eng_p):
                    eng_p.active = True
                    self.dycore.atmosphere.saved = self.dycore._rebuild_saved_diagnostics()
                    self._pin_start(k)
                    _, _, prepared = self._prepare_atm_scal(self.obs_cache)
                    eng_p.active = False
                a_th, a_pi = _temperature_reverse(prepared, aatm["temperature"])
                eng_p.add_grad(prepared.th_p, a_th)
                eng_p.add_grad(prepared.pi_p, cp.asarray(aatm["exner"]) + a_pi)
                del a_th, a_pi
                for key, arr in (("u", prepared.u_p), ("v", prepared.v_p), ("pressure", prepared.pres_hyd_p),
                                 ("p_interface", prepared.pres2_hyd_p), ("z_interface", prepared.z_p),
                                 ("w", getattr(prepared, "w_p", None)), ("rho_dry", getattr(prepared, "rho_dry", None))):
                    if key in aatm and arr is not None:
                        eng_p.add_grad(arr, cp.asarray(aatm[key]))
                for nm in self.scalar_names:
                    if nm in ascal:
                        eng_p.add_grad(prepared.species_p[nm], cp.asarray(ascal[nm]))
                eng_p.reverse_all()
                for key in PROG_KEYS:
                    g = eng_p.grad_view(in_handles[key], create=False)
                    xbar[key] = xbar_dyn[key] + (host(g) if g is not None else 0.0)
            del aatm, ascal, xbar_dyn, in_arrs, prepared
            release_card()
            memlog(f"step {k}: after the preparation reverse")
            if _do_tel:
                from woof.ad.gfs_v17.stabilize import format_telemetry_line, state_telemetry_record
                rec_a = state_telemetry_record(
                    k, "ad_step_end", xbar, scalar_names=self.scalar_names,
                    slot_counts=getattr(self.physics_op, "last_slot_counts", None),
                    lagged_rate=a_rate,
                    pool=a_pool,
                )
                self.ad_telemetry.append(rec_a)
                print(format_telemetry_line(rec_a), flush=True)
        return {k: cp.asarray(v) for k, v in xbar.items()}

    def _phase2_ad_many(self, k: int, xbars: list[dict], a_rates: list[Any], a_surfaces: list[Any],
                        *, tape_batch: int = AD_TAPE_BATCH) -> list[dict[str, np.ndarray]]:
        """Multi-seed phase-two (TEMPO) reverse: one ``phase2.forward`` for every seed, then bounded-batch
        reverse of the phase-two prep/recovery kernels."""
        cp = _cp()
        from .compiled import engine as E
        from .compiled.dycore import PROG_KEYS
        from ..cuda_physics_v841 import RV_OVER_RD_F32
        n = len(xbars)
        if n == 0:
            return []
        if n == 1:
            mid = self._phase2_ad(k, xbars[0], a_rates[0], a_surfaces[0])
            return [{key: cp.asnumpy(v).astype(np.float64, copy=False) for key, v in mid.items()}]
        host = lambda a: cp.asnumpy(a).astype(np.float64, copy=False)
        rvord = float(RV_OVER_RD_F32)
        E.restore_dycore_state(self.dycore, self.mid_snaps[k], rebuild_saved=True)
        # Run TEMPO forward ONCE and extract every seed's TEMPO adjoint onto the host before releasing TEMPO's tape.
        back_host: list[dict[str, Any]] = []
        a_rho_host: list[np.ndarray] = []
        a_tmb_host: list[np.ndarray] = []
        eng0 = self._new_ad_engine()
        batch_size = n if eng0.offload_intermediates else max(1, int(tape_batch))
        results: list[dict[str, np.ndarray] | None] = [None] * n
        try:
            with eng0:
                self._mark_static(eng0)
                in_arrs = E.dycore_state_arrays(self.dycore, include_saved=False)
                in_handles = eng0.protect_state(in_arrs)
                with E.observing(self.dycore, self.obs_cache, eng0):
                    eng0.active = True
                    self.dycore.atmosphere.saved = self.dycore._rebuild_saved_diagnostics()
                    self._pin_saved(k)
                    prepared, species, theta_m_before = self._phase2_inputs(self.obs_cache)
                    eng0.active = False
                self._refuse_unhandled(eng0, "the phase-two adjoint")
                rec = self._phase2_run(prepared.th_p, prepared.pres_p, prepared.z_p, prepared.w_p, species)
                try:
                    th_new = rec["theta"].astype(cp.float64)
                    qv_new = rec["species"]["qv"]
                    mask = ~cp.signbit(qv_new)
                    coeff = 1.0 + rvord * cp.where(mask, qv_new.astype(cp.float64), 0.0)
                    rho = self.dycore.atmosphere.state.rho.astype(cp.float64)
                    pol = getattr(self, "stabilize_policy", None)
                    for lane in range(n):
                        a_rt = cp.asarray(xbars[lane]["rho_theta"], dtype=cp.float64)
                        a_rate = (cp.zeros_like(th_new) if a_rates[lane] is None
                                  else cp.asarray(a_rates[lane], dtype=cp.float64))
                        # the transpose of the tangent's lagged-rate scale (C._phase2_tl), as the one-seed _phase2_ad
                        # applies it.  THE BREAKAGE THIS PREVENTS: with WOOF_AD_STAB_LAGGED_RATE_SCALE (or the 6h
                        # preset) the batched reverse of the adjoint-test door used the unscaled rate while the
                        # tangent scaled it, so the door's dot pair compared two different operators.
                        a_rate = C.scale_lagged_rate(pol, a_rate)
                        a_thm_after = a_rt * rho + a_rate / float(self.dt)
                        a_rho = a_rt * th_new * coeff
                        a_tmb = -a_rate / float(self.dt)
                        a_th = a_thm_after * coeff
                        xs = cp.asarray(xbars[lane]["scalars"], dtype=cp.float64)
                        a_q_out = {}
                        for i, nm in enumerate(self.scalar_names):
                            if nm in species:
                                a_q_out[nm] = xs[i].copy()
                        a_q_out["qv"] = a_q_out["qv"] + cp.where(mask, a_thm_after * th_new * rvord, 0.0)
                        asfc = (None if a_surfaces[lane] is None
                                else {sn: cp.asarray(sv, dtype=cp.float64) for sn, sv in a_surfaces[lane].items()})
                        back = self.phase2.ad(rec, a_th, a_q_out, asfc)
                        back_host.append({
                            "theta": host(back["theta"]),
                            "pressure": host(back["pressure"]),
                            "z_interface": host(back["z_interface"]),
                            "w_interface": host(back["w_interface"]),
                            "species": {sn: host(sv) for sn, sv in back["species"].items()},
                        })
                        a_rho_host.append(host(a_rho))
                        a_tmb_host.append(host(a_tmb))
                        del a_rt, a_rate, a_thm_after, a_rho, a_tmb, a_th, xs, a_q_out, asfc, back
                finally:
                    del rec
                    self.phase2.release()
                # Batch 0 reuses eng0's already-recorded prep tape.
                b_end = min(n, batch_size)
                sc = in_arrs["scalars"]

                def _make_seed(eng, in_a, prep, spec, tmb, lane_idx):
                    def _seed():
                        xb = xbars[lane_idx]
                        bh = back_host[lane_idx]
                        eng.add_grad(in_a["rho"], cp.asarray(xb["rho"], dtype=cp.float64) + cp.asarray(a_rho_host[lane_idx]))
                        eng.add_grad(in_a["rho_u"], cp.asarray(xb["rho_u"], dtype=cp.float64))
                        eng.add_grad(in_a["rho_w"], cp.asarray(xb["rho_w"], dtype=cp.float64))
                        xs_l = cp.asarray(xb["scalars"], dtype=cp.float64)
                        sc_a = in_a["scalars"]
                        for i, nm in enumerate(self.scalar_names):
                            if nm not in spec:
                                eng.add_grad(sc_a[i], xs_l[i])
                        for nm, arr in spec.items():
                            eng.add_grad(arr, cp.asarray(bh["species"][nm]))
                        eng.add_grad(prep.th_p, cp.asarray(bh["theta"]))
                        eng.add_grad(prep.pres_p, cp.asarray(bh["pressure"]))
                        eng.add_grad(prep.z_p, cp.asarray(bh["z_interface"]))
                        eng.add_grad(prep.w_p, cp.asarray(bh["w_interface"]))
                        eng.add_grad(tmb, cp.asarray(a_tmb_host[lane_idx]))
                    return _seed

                def _make_read(eng, in_a, in_h):
                    def _read(_lane):
                        return {
                            key: (host(eng.grad_view(in_h[key], create=False))
                                  if eng.grad_view(in_h[key], create=False) is not None
                                  else np.zeros(in_a[key].shape, dtype=np.float64))
                            for key in PROG_KEYS
                        }
                    return _read

                seed_fns = [_make_seed(eng0, in_arrs, prepared, species, theta_m_before, li) for li in range(0, b_end)]
                batch_res = eng0.reverse_many(seed_fns, _make_read(eng0, in_arrs, in_handles))
                for li, res in enumerate(batch_res):
                    results[li] = res
            for b0 in range(batch_size, n, batch_size):
                b1 = min(n, b0 + batch_size)
                E.restore_dycore_state(self.dycore, self.mid_snaps[k], rebuild_saved=True)
                with self._new_ad_engine() as eng:
                    self._mark_static(eng)
                    in_arrs = E.dycore_state_arrays(self.dycore, include_saved=False)
                    in_handles = eng.protect_state(in_arrs)
                    with E.observing(self.dycore, self.obs_cache, eng):
                        eng.active = True
                        self.dycore.atmosphere.saved = self.dycore._rebuild_saved_diagnostics()
                        self._pin_saved(k)
                        prepared, species, theta_m_before = self._phase2_inputs(self.obs_cache)
                        eng.active = False
                    seed_fns = [_make_seed(eng, in_arrs, prepared, species, theta_m_before, li) for li in range(b0, b1)]
                    batch_res = eng.reverse_many(seed_fns, _make_read(eng, in_arrs, in_handles))
                    for off, res in enumerate(batch_res):
                        results[b0 + off] = res
        finally:
            release_card()
        return results  # type: ignore[return-value]

    @_gives_back_pinned_tape
    def run_ad_many(self, seeds: Sequence[Mapping[str, Any]], *, tape_batch: int = AD_TAPE_BATCH) -> list[dict[str, Any]]:
        """Multi-seed reverse adjoint over one window pass: reuses each chunk's physics replay, TEMPO's forward,
        and (in offload mode or bounded batches) the dynamics and preparation tapes across all seeds.

        A singleton delegates directly to :meth:`run_ad` for bitwise parity. If a batch exhausts the card,
        retry the unfinished seeds in smaller batches. On a shared 16 GB card the dynamics' FCT reverse
        ran out while allocating a second lane's gradient, after the window had already been recorded.
        """
        width = len(seeds)
        if width == 0:
            return []
        if width == 1:
            return [self.run_ad(seeds[0])]

        cp = _cp()
        oom = cp.cuda.memory.OutOfMemoryError
        outputs = []
        while len(outputs) < len(seeds):
            start = len(outputs)
            batch = seeds[start:start + width]
            if len(batch) == 1:
                # Keep completed seeds on the host while the next seed uses the card.
                from .compiled.dycore import PROG_KEYS
                seed = dict(batch[0])
                for key in PROG_KEYS:
                    if key not in seed:
                        seed[key] = np.zeros(self.x0[key].shape, np.float64)
                outputs.append({k: cp.asnumpy(v) for k, v in self.run_ad(seed).items()})
                continue
            try:
                outputs.extend(self._run_ad_batch(batch, tape_batch=tape_batch))
                continue
            except (oom, RuntimeError) as exc:
                # StepTape wraps a failed reverse callback with its kernel and lane.
                if not (isinstance(exc, oom) or isinstance(exc.__cause__, oom)):
                    raise
            # Outside the handler: its traceback held the engine's lane gradients and replay temporaries.
            self._release_failed_ad_batch()
            # Even the halved outer batch can exceed the tape width (15 -> 7 still uses four gradients).
            tape_batch = max(1, min(len(batch), tape_batch) // 2)
            width = len(batch) // 2
            print(f"gfs_v17 adjoint: out of card memory with {len(batch)} seed lanes; "
                  f"retrying the remaining {len(seeds) - start} seeds with {width} at a time", flush=True)
        return outputs

    def _release_failed_ad_batch(self) -> None:
        """Free cyclic replay bindings and reusable dynamics tape scratch before retrying a card allocation."""
        import gc
        from .compiled.kernels import mpas_dycore_ad
        if self.phase2 is not None:
            self.phase2.release()  # its forward can fail before handing the caller a record
        physics = self.physics_op
        if isinstance(physics, WindowPhysics):
            # A failed chunk replay can leave its partial record installed. The retry uses ck_atm/ck_scal/ck_pool.
            physics._radii_rec = None
            physics.persistent_fields = {}
            physics._install({name: {} for name in ("step_twins", "step_rad_twins", "step_rad_snaps",
                                                    "step_mp_twins", "step_atm", "step_scal", "step_gfs_after",
                                                    "step_stab_weights")})
        gc.collect()
        mpas_dycore_ad.clear_tape_pool()  # drops its scratch arrays and returns idle CuPy blocks to the card

    def _run_ad_batch(self, seeds: Sequence[Mapping[str, Any]], *, tape_batch: int) -> list[dict[str, Any]]:
        """Replay the recorded window for one multi-seed batch."""
        n = len(seeds)
        cp = _cp()
        from .compiled import engine as E
        from .compiled.dycore import PROG_KEYS
        host = lambda a: cp.asnumpy(a).astype(np.float64, copy=False)
        xbars = [
            {key: (np.asarray(cp.asnumpy(s[key]) if isinstance(s[key], cp.ndarray) else s[key],
                              dtype=np.float64).copy()
                   if key in s else np.zeros(self.x0[key].shape, dtype=np.float64))
             for key in PROG_KEYS}
            for s in seeds
        ]
        a_pools = [self._pool_seed() for _ in range(n)]
        a_rates: list[Any] = [None] * n
        phase2 = getattr(self, "phase2", None)
        lagged_in = getattr(self, "lagged_in", [])
        # before each dynamics reverse: at least the room the door prices that phase at (physics_trim_floor)
        dyn_floor = physics_trim_floor(int(cp.cuda.runtime.memGetInfo()[1]), self.ad_dynamics_bytes)
        for k in reversed(range(self.nsteps)):
            # (0) after-microphysics + phase-two (TEMPO) reverse
            if phase2 is not None:
                a_surfaces, a_pools = self.physics_op.after_microphysics_ad_many(k, a_pools, self.dt)
                xbars = self._phase2_ad_many(k, xbars, a_rates, a_surfaces, tape_batch=tape_batch)
                del a_surfaces
                release_card()
            # what the physics' reverse of step k + 1 left warm goes before this step's dynamics reverse needs the room
            self._trim_physics_card(dyn_floor, emergency_bytes=dyn_floor)
            memlog(f"step {k}: before the dynamics multi-seed reverse ({n} seeds)")
            # (1) dynamics + external tendency reverse (all seeds in 1 replay under offload, else bounded batches)
            xbars_dyn: list[dict[str, np.ndarray]] = [{} for _ in range(n)]
            atends: list[dict[str, np.ndarray]] = [{} for _ in range(n)]
            next_rates: list[Any] = [None] * n
            dyn_batch = n if self.ad_offload_dir else max(1, int(tape_batch))
            diabatic = lagged_in[k] if k < len(lagged_in) else None
            dyn_words = {"diabatic": diabatic} if phase2 is not None else {}
            for b0 in range(0, n, dyn_batch):
                b1 = min(n, b0 + dyn_batch)
                E.restore_dycore_state(self.dycore, self.state_snaps[k], rebuild_saved=True)
                ext_dev = {f: cp.asarray(h, dtype=cp.float32) for f, h in self.ext_tables[k].items()}
                self._offload_now = True
                try:
                    eng_d = self._new_ad_engine()
                finally:
                    self._offload_now = False
                with eng_d:
                    self._mark_static(eng_d)
                    in_arrs = E.dycore_state_arrays(self.dycore, include_saved=False)
                    in_handles = eng_d.protect_state(in_arrs)
                    ext_handles = eng_d.protect_state(ext_dev)
                    diab_handle = eng_d.protect_state({"d": diabatic})["d"] if diabatic is not None else None
                    with E.observing(self.dycore, self.obs_cache, eng_d):
                        eng_d.active = True
                        self.dycore.atmosphere.saved = self.dycore._rebuild_saved_diagnostics()
                        self._pin_start(k)
                        try:
                            self._run_dynamics_step_with_ext(ext_dev, self.obs_cache, **dyn_words)
                        except cp.cuda.memory.OutOfMemoryError:
                            memlog(f"step {k}: OUT OF MEMORY in the dynamics taped forward", eng_d)
                            raise
                        eng_d.active = False
                    out_arrs = E.dycore_state_arrays(self.dycore, include_saved=True)

                    def _dyn_seed(li):
                        def _fn():
                            for key in PROG_KEYS:
                                if key in out_arrs:
                                    eng_d.add_grad(out_arrs[key], cp.asarray(xbars[li][key]))
                        return _fn

                    def _dyn_read(_lane):
                        xd = {}
                        for key in PROG_KEYS:
                            g = eng_d.grad_view(in_handles[key], create=False)
                            xd[key] = host(g) if g is not None else np.zeros(in_arrs[key].shape, np.float64)
                        at = {}
                        for f, ext_arr in ext_dev.items():
                            g = eng_d.grad_view(ext_handles[f], create=False)
                            at[C.EXT_TO_TEND_KEY[f]] = host(g) if g is not None else np.zeros(ext_arr.shape, np.float64)
                        ar = None
                        if diab_handle is not None:
                            g = eng_d.grad_view(diab_handle, create=False)
                            ar = host(g) if g is not None else None
                        return xd, at, ar

                    batch_out = eng_d.reverse_many([_dyn_seed(li) for li in range(b0, b1)], _dyn_read)
                    for off, (xd, at, ar) in enumerate(batch_out):
                        xbars_dyn[b0 + off] = xd
                        atends[b0 + off] = at
                        next_rates[b0 + off] = ar
                    del batch_out
                del ext_dev, in_arrs, out_arrs
                release_card()
            a_rates = next_rates
            memlog(f"step {k}: after the dynamics multi-seed reverse")
            # (2) physics reverse: ONE chunk replay across all n seeds
            aatms, ascals, a_pools = self.physics_op.ad_step_many(k, atends, a_pools, self.dt)
            del atends
            memlog(f"step {k}: after the physics multi-seed reverse")
            # (3) prep reverse
            prep_batch = n if (self.ad_offload_dir and self.ad_offload_prep) else max(1, int(tape_batch))
            for b0 in range(0, n, prep_batch):
                b1 = min(n, b0 + prep_batch)
                E.restore_dycore_state(self.dycore, self.state_snaps[k], rebuild_saved=True)
                self._offload_now = bool(self.ad_offload_prep)
                try:
                    eng_p = self._new_ad_engine()
                finally:
                    self._offload_now = False
                with eng_p:
                    self._mark_static(eng_p)
                    in_arrs = E.dycore_state_arrays(self.dycore, include_saved=False)
                    in_handles = eng_p.protect_state(in_arrs)
                    with E.observing(self.dycore, self.obs_cache, eng_p):
                        eng_p.active = True
                        self.dycore.atmosphere.saved = self.dycore._rebuild_saved_diagnostics()
                        self._pin_start(k)
                        _, _, prepared = self._prepare_atm_scal(self.obs_cache)
                        eng_p.active = False

                    def _prep_seed(li):
                        def _fn():
                            aa = aatms[li]
                            asc = ascals[li]
                            a_th, a_pi = _temperature_reverse(prepared, aa["temperature"])
                            eng_p.add_grad(prepared.th_p, a_th)
                            eng_p.add_grad(prepared.pi_p, cp.asarray(aa["exner"]) + a_pi)
                            del a_th, a_pi
                            for key, arr in (("u", prepared.u_p), ("v", prepared.v_p), ("pressure", prepared.pres_hyd_p),
                                             ("p_interface", prepared.pres2_hyd_p), ("z_interface", prepared.z_p),
                                             ("w", getattr(prepared, "w_p", None)), ("rho_dry", getattr(prepared, "rho_dry", None))):
                                if key in aa and arr is not None:
                                    eng_p.add_grad(arr, cp.asarray(aa[key]))
                            for nm in self.scalar_names:
                                if nm in asc:
                                    eng_p.add_grad(prepared.species_p[nm], cp.asarray(asc[nm]))
                        return _fn

                    def _prep_read(lane):
                        li = b0 + lane
                        out = {}
                        for key in PROG_KEYS:
                            g = eng_p.grad_view(in_handles[key], create=False)
                            out[key] = xbars_dyn[li][key] + (host(g) if g is not None else 0.0)
                        xbars_dyn[li] = {}
                        aatms[li] = {}
                        ascals[li] = {}
                        return out

                    batch_x = eng_p.reverse_many([_prep_seed(li) for li in range(b0, b1)], _prep_read)
                    for off, xb_new in enumerate(batch_x):
                        xbars[b0 + off] = xb_new
                    del batch_x
                del in_arrs, prepared
                release_card()
            del aatms, ascals, xbars_dyn
            memlog(f"step {k}: after the preparation multi-seed reverse")
        # Return the completed host float64 arrays directly (no extra copy and no multi-lane VRAM spike).
        return xbars

    def run_tl_many(self, dirs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        """Multi-direction forward tangent-linear over one window pass: replays each chunk's physics forward ONCE
        across all directions. Singleton delegates directly to :meth:`run_tl` for bitwise parity."""
        n = len(dirs)
        if n == 0:
            return []
        if n == 1:
            return [self.run_tl(dirs[0])]
        cp = _cp()
        from .compiled import engine as E
        from .compiled.dycore import PROG_KEYS
        tl_dtype = cp.float64 if self.prec == "f64" else cp.float32
        np_tl = np.float64 if self.prec == "f64" else np.float32
        host64 = lambda a: cp.asnumpy(a).astype(np.float64, copy=False)
        dxs = [
            {key: (np.asarray(cp.asnumpy(d[key]) if isinstance(d[key], cp.ndarray) else d[key],
                              dtype=np_tl).copy()
                   if key in d else np.zeros(self.x0[key].shape, dtype=np_tl))
             for key in PROG_KEYS}
            for d in dirs
        ]
        d_pools: list[Any] = [None] * n
        d_rates: list[Any] = [None] * n
        phase2 = getattr(self, "phase2", None)
        lagged_in = getattr(self, "lagged_in", [])
        for k in range(self.nsteps):
            datms: list[dict[str, np.ndarray]] = []
            dscals: list[dict[str, np.ndarray]] = []
            # (A) Prep TL per lane (copied to host so card memory stays at 1 lane)
            for lane in range(n):
                E.restore_dycore_state(self.dycore, self.state_snaps[k], rebuild_saved=True)
                with self._new_tl_engine() as eng_p:
                    st_arrs = E.dycore_state_arrays(self.dycore)
                    for key in PROG_KEYS:
                        eng_p.set_tl(st_arrs[key], cp.asarray(dxs[lane][key], dtype=tl_dtype))
                    with E.observing(self.dycore, self.obs_cache, eng_p):
                        eng_p.tl_active = True
                        self.dycore.atmosphere.saved = self.dycore._rebuild_saved_diagnostics()
                        self._pin_start(k)
                        _, _, prepared = self._prepare_atm_scal(self.obs_cache)
                        eng_p.tl_active = False

                    def _tv64(arr):
                        v = eng_p.tl_view(arr, create=False)
                        return v.astype(cp.float64) if v is not None else cp.zeros(arr.shape, dtype=cp.float64)

                    d_th = _tv64(prepared.th_p)
                    d_pi = _tv64(prepared.pi_p)
                    # the temperature's tangent: the rule generated from the forward's kernel (window_rules)
                    _, d_temp = WR.host_temperature_tangent(prepared.th_p, prepared.pi_p, d_th, d_pi)
                    datms.append({
                        "temperature": host64(d_temp),
                        "u": host64(_tv64(prepared.u_p)),
                        "v": host64(_tv64(prepared.v_p)),
                        "pressure": host64(_tv64(prepared.pres_hyd_p)),
                        "p_interface": host64(_tv64(prepared.pres2_hyd_p)),
                        "z_interface": host64(_tv64(prepared.z_p)),
                        "exner": host64(d_pi),
                        "w": host64(_tv64(prepared.w_p)),
                        "rho_dry": host64(_tv64(prepared.rho_dry)),
                    })
                    dscals.append({nm: host64(_tv64(prepared.species_p[nm])) for nm in self.scalar_names})
                release_card()
            # (B) Physics TL: ONE chunk replay across all n directions
            dtends, d_pools = self.physics_op.tl_step_many(k, datms, dscals, d_pools, self.dt)
            del datms, dscals
            # (C) Dynamics + Phase 2 + after-microphysics TL per lane
            diabatic = lagged_in[k] if k < len(lagged_in) else None
            for lane in range(n):
                E.restore_dycore_state(self.dycore, self.state_snaps[k], rebuild_saved=True)
                ext_dev = {fname: cp.asarray(harr, dtype=cp.float32) for fname, harr in self.ext_tables[k].items()}
                dext_dev = {
                    fname: cp.ascontiguousarray(cp.asarray(dtends[lane][C.EXT_TO_TEND_KEY[fname]], dtype=tl_dtype))
                    for fname in ext_dev
                    if C.EXT_TO_TEND_KEY[fname] in dtends[lane]
                }
                with self._new_tl_engine() as eng_d:
                    st_arrs = E.dycore_state_arrays(self.dycore)
                    for key in PROG_KEYS:
                        eng_d.set_tl(st_arrs[key], cp.asarray(dxs[lane][key], dtype=tl_dtype))
                    for fname, ext_arr in ext_dev.items():
                        if fname in dext_dev:
                            eng_d.set_tl(ext_arr, dext_dev[fname])
                    if diabatic is not None and d_rates[lane] is not None:
                        eng_d.set_tl(diabatic, cp.asarray(d_rates[lane], dtype=tl_dtype))
                    with E.observing(self.dycore, self.obs_cache, eng_d):
                        eng_d.tl_active = True
                        self.dycore.atmosphere.saved = self.dycore._rebuild_saved_diagnostics()
                        self._pin_start(k)
                        self._run_dynamics_step_with_ext(ext_dev, self.obs_cache, diabatic=diabatic)
                        eng_d.tl_active = False
                    out_arrs = E.dycore_state_arrays(self.dycore)
                    dx_dev = {
                        key: (
                            eng_d.tl_view(out_arrs[key], create=False).copy()
                            if eng_d.tl_view(out_arrs[key], create=False) is not None
                            else cp.zeros(out_arrs[key].shape, dtype=tl_dtype)
                        )
                        for key in PROG_KEYS
                    }
                del ext_dev, dext_dev
                if phase2 is not None:
                    dx_dev, d_rate_dev = self._phase2_tl(k, dx_dev)
                    d_rates[lane] = cp.asnumpy(d_rate_dev).astype(np_tl, copy=False) if d_rate_dev is not None else None
                    if hasattr(self.physics_op, "after_microphysics_tl"):
                        d_pools[lane] = self.physics_op.after_microphysics_tl(k, self._d_surface, d_pools[lane], self.dt)
                    self._d_surface = None
                dxs[lane] = {key: cp.asnumpy(v).astype(np_tl, copy=False) for key, v in dx_dev.items()}
                del dx_dev
                release_card()
            del dtends
        # Return the completed host arrays directly (no extra copy and no multi-lane VRAM spike).
        return dxs

    def record_forward(self, nsteps: int):
        from .compiled import engine as E
        if not _fast_ckpt_enabled():
            E.restore_dycore_state(self.dycore, self.x0, rebuild_saved=True)
            self.physics_op.reset(keep=True)
            return super().record_forward(nsteps)
        cp = _cp()
        _fast_restore_dycore_state(self.dycore, self.x0, rebuild_saved=True)
        self.physics_op.reset(keep=True)
        self.nsteps = int(nsteps)
        self.state_snaps = []
        self.ext_tables = []
        self.physics_op.step_twins.clear()
        self.physics_op.step_rad_twins.clear()
        self.physics_op.step_rad_snaps.clear()
        self.physics_op.step_mp_twins.clear()
        self.physics_op.step_atm.clear()
        self.physics_op.step_scal.clear()
        self.physics_op.step_gfs_after.clear()
        if hasattr(self.physics_op, "step_mp_post"):
            self.physics_op.step_mp_post.clear()
        if hasattr(self.physics_op, "step_stab_weights"):
            self.physics_op.step_stab_weights.clear()
        self.mid_snaps = []
        self.lagged_in = []
        self.lagged_out = []
        self.reset_carry()

        t0 = time.perf_counter()
        self.dycore.atmosphere.saved = self.dycore._rebuild_saved_diagnostics()
        self._pin_start(0)
        for k in range(self.nsteps):
            self.state_snaps.append(_fast_snapshot_dycore_state(self.dycore))
            atm, scal, _ = self._prepare_atm_scal(self.obs_cache)
            tend = self.physics_op.forward_step(k, atm, scal, self.dt)
            ext_dev = {}
            for fname in C.ET.FIELDS:
                tkey = C.EXT_TO_TEND_KEY[fname]
                if tkey in tend:
                    ext_dev[fname] = cp.ascontiguousarray(tend[tkey], dtype=cp.float32)
            self.ext_tables.append(_to_host(ext_dev))
            self.lagged_in.append(self._lagged)
            self._run_dynamics_step_with_ext(ext_dev, self.obs_cache, diabatic=self._lagged)
            if self.phase2 is not None:
                self.mid_snaps.append(_fast_snapshot_dycore_state(self.dycore))
                self._lagged, rec2 = self._phase2_forward(self.obs_cache)
                self.lagged_out.append(self._lagged)
                self._after_microphysics(k, rec2)
        self.physics_op.flush_carried_to_host()
        cp.cuda.Stream.null.synchronize()
        self.forward_seconds = time.perf_counter() - t0
        return _fast_snapshot_dycore_state(self.dycore)

    #: columns in a physics chunk the last wide forward had to come down to (None: none had to)
    forward_columns_found: int | None = None

    def forward_from(self, x: Mapping[str, np.ndarray], nsteps: int,
                     carried_out: dict | None = None,
                     branch_record=None) -> dict[str, np.ndarray]:
        """The window's forward from the start ``x`` (a snapshot of the dycore state), keeping nothing; the dycore
        is left at the window's recorded start afterwards.  ``carried_out`` (gates): filled with this forward's
        GFS pool at its end, {chunk: host fields}.  ``branch_record`` (comparison forwards only): optional
        :class:`woof.hex.ad.gfs_v17_branches.BranchRecord` populated with the forward's own discrete switches.

        The physics runs as many columns at a time as the card has room for (:func:`free_forward_columns`): the
        window's own chunk is sized for the reverse.  At 120 km a step took 36 s in the window's chunks of 2,048 and
        TEMPO's tiles of 512, and 5.4 s in chunks of 13,654 and tiles of 8,192, with every word of the end state the
        same (one 24 GB card, 19 Dec 2026).  ``carried_out`` and ``branch_record`` are read by chunk, so they keep the
        window's own."""
        if branch_record is not None or carried_out is not None:
            return self._forward_from(x, nsteps, carried_out, branch_record)
        return in_wide_chunks(self.physics_op, int(np.asarray(x["rho"]).shape[-1]), self,
                              lambda: self._forward_from(x, nsteps))

    def _forward_from(self, x: Mapping[str, np.ndarray], nsteps: int,
                      carried_out: dict | None = None,
                      branch_record=None) -> dict[str, np.ndarray]:
        cp = _cp()
        from .compiled import engine as E
        restore_fn = _fast_restore_dycore_state if _fast_ckpt_enabled() else E.restore_dycore_state
        snap_fn = _fast_snapshot_dycore_state if _fast_ckpt_enabled() else E.snapshot_dycore_state
        restore_fn(self.dycore, x, rebuild_saved=True)
        op: WindowPhysics = self.physics_op
        kept = (op.keep, op.ck_atm, op.ck_scal, op.ck_pool, dict(op.carried), op.sigma,
                getattr(self, "_lagged", None), op._fast_gpu_resident,
                getattr(op, "checkpoint_bytes", 0), getattr(op, "peak_carried_bytes", 0),
                getattr(self, "_branch_recorder", None), getattr(op, "_branch_recorder", None))
        op.keep = False
        op._fast_gpu_resident = False
        self._branch_recorder = branch_record
        op._branch_recorder = branch_record
        try:
            if hasattr(self, "reset_carry"):
                self.reset_carry()   # a window starts without a lagged microphysics heating, as the forecast does
            self.dycore.atmosphere.saved = self.dycore._rebuild_saved_diagnostics()
            self._offset_start()
            for k in range(int(nsteps)):
                atm, scal, _ = self._prepare_atm_scal(self.obs_cache)
                tend = op.forward_step(k, atm, scal, self.dt)
                ext = {f: cp.ascontiguousarray(tend[C.EXT_TO_TEND_KEY[f]], dtype=cp.float32)
                       for f in C.ET.FIELDS if C.EXT_TO_TEND_KEY[f] in tend}
                if hasattr(self, "dynamics_and_phase2"):   # the dynamics, TEMPO as phase two, the host's after-step
                    self.dynamics_and_phase2(ext, self.obs_cache, k)
                else:
                    self._run_dynamics_step_with_ext(ext, self.obs_cache)
                    if branch_record is not None:
                        branch_record.record_dycore_step(k, self.dycore.atmosphere.state.scalars, self.scalar_names)
            cp.cuda.Stream.null.synchronize()
            end = snap_fn(self.dycore)
            if carried_out is not None:
                op.flush_carried_to_host()
                carried_out.update(op.carried)
        finally:
            (op.keep, op.ck_atm, op.ck_scal, op.ck_pool, op.carried, op.sigma, self._lagged,
             op._fast_gpu_resident, op.checkpoint_bytes, op.peak_carried_bytes,
             self._branch_recorder, op._branch_recorder) = kept
            restore_fn(self.dycore, self.x0, rebuild_saved=True)
        return end


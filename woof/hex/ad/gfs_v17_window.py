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
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

import numpy as np

from . import gfs_v17_coupled as C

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


class WindowError(RuntimeError):
    """A gfs_v17 window cannot be run as asked, with the reason named."""


def _cp():
    import cupy as cp
    return cp


def column_chunks(ncol: int, chunk_cols: int) -> list[slice]:
    """The column slices the physics runs: all columns at once when ``chunk_cols`` is 0 or not smaller."""
    step = int(chunk_cols) if chunk_cols and int(chunk_cols) < ncol else ncol
    return [slice(c0, min(ncol, c0 + step)) for c0 in range(0, ncol, step)]


def _cols_of(value, ncol: int, sl: slice):
    """``value``'s columns ``sl`` (its last axis is the column axis when it has ``ncol`` entries)."""
    cp = _cp()
    if hasattr(value, "shape") and getattr(value, "ndim", 0) > 0 and value.shape[-1] == ncol:
        if isinstance(value, np.ndarray):   # a host array: only the chunk goes to the card
            return cp.asarray(np.ascontiguousarray(value[..., sl]))
        return cp.ascontiguousarray(cp.asarray(value)[..., sl])
    return value


def _to_host(fields: Mapping[str, Any]) -> dict:
    cp = _cp()
    return {k: (cp.asnumpy(v) if isinstance(v, cp.ndarray) else v) for k, v in fields.items()}


def _to_card(fields: Mapping[str, Any]) -> dict:
    cp = _cp()
    return {k: (cp.asarray(v) if isinstance(v, np.ndarray) else v) for k, v in fields.items()}


def _tree_to_host(tree):
    """A nested dict of card arrays (a twin's record) moved to the host."""
    cp = _cp()
    if isinstance(tree, Mapping):
        return {k: _tree_to_host(v) for k, v in tree.items()}
    return cp.asnumpy(tree) if isinstance(tree, cp.ndarray) else tree


def _tree_to_card(tree):
    cp = _cp()
    if isinstance(tree, Mapping):
        return {k: _tree_to_card(v) for k, v in tree.items()}
    return cp.asarray(tree) if isinstance(tree, np.ndarray) else tree


def _pool_to_host(pool):
    """A derivative pool (woof.ad.gfs_v17.pool.DerivPool) moved to the host between steps: (layout, arrays)."""
    if pool is None:
        return None
    return pool._layout(), _to_host(dict(pool))


def _pool_to_card(saved):
    if saved is None:
        return None
    from woof.ad.gfs_v17.pool import DerivPool
    layout, arrays = saved
    return DerivPool(layout, _to_card(arrays))


def reset_names() -> frozenset:
    """The GFS pool fields the forecast's host resets at the start of every step (GfsV17Host._reset's lists)."""
    from woof.core.gfs_surface import _RESET_HUGE, _RESET_ONE, _RESET_ZERO
    from woof.core.gfs_v17_bind import surface_map
    names = {}
    for m in surface_map().values():
        for fld, a in m.items():
            names.setdefault(fld, a["standard_name"])
    return frozenset(names[f] for lst in (_RESET_HUGE, _RESET_ZERO, _RESET_ONE) for f in lst if f in names)


def _shared_with_first(pool: dict, first: dict | None) -> dict:
    """A later step's checkpoint of a chunk's pool, holding the first step's own array wherever this one is equal
    to it (most of the pool is the start's static and land fields), so the host keeps each such array once."""
    if not first:
        return pool
    for name, value in pool.items():
        base = first.get(name)
        if (isinstance(value, np.ndarray) and isinstance(base, np.ndarray) and value.shape == base.shape
                and value.dtype == base.dtype and np.array_equal(value, base, equal_nan=value.dtype.kind == "f")):
            pool[name] = base
    return pool


def release_card() -> None:
    """Drop what Python still holds in reference cycles (a step's bindings and twins), then give CuPy's cached
    blocks back, so the next derivative engine starts on what is really in use."""
    import gc
    gc.collect()
    _cp().get_default_memory_pool().free_all_blocks()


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

    def reset(self, keep: bool = True) -> None:
        self.keep = keep
        self.ck_atm, self.ck_scal, self.ck_pool, self.carried = [], [], [], {}
        self.ck_mp, self.after_atm = [], {}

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
        tw = getattr(self, "_radii_tw", None)
        if tw is None or getattr(self, "_radii_nz", None) != nz:
            from woof.ad.tempo_gfs.runtime import TempoGfsTwin
            from woof.core.tempo_runtime import TempoRuntime
            from woof.tempo_assets import ensure_tempo_tables
            rt = TempoRuntime(table_dir=ensure_tempo_tables(), nz_max=nz, hailaware=False, version="v3.2.5",
                              host_constants="gfs")
            tw = TempoGfsTwin(rt, nz)
            self._radii_nz = nz
            self._radii_tw = tw
        return tw

    def _record_radii(self, k: int, atm_c: dict, scal_c: dict, dt: float) -> None:
        """On a radiation step: TEMPO's radii of this chunk (GFS v17's radiation pre-step, by the radii twin's own
        record, binary64), handed to the radiation step as ``radii``, the record kept for the tangent and adjoint.
        THE BREAKAGE THIS PREVENTS: the coupled step's radiation read the start pool's radii (none: refused) on
        a real 60 km start; the forecast forms them from the step's own state at every radiation step."""
        self._radii_rec = None
        if not hasattr(self, "radii") or self.land is None or not self._is_radiation_step(k, dt):
            return
        cp = _cp()
        from woof.ad.gfs_v17.radiation.step import RADII
        fields, th, pii, p = self._radii_inputs(atm_c, scal_c)
        nz, n = (int(s) for s in fields["t"].shape)
        sl = getattr(self, "chunk_slice", None) or slice(0, n)
        land = cp.asarray(np.asarray(self.land, np.float32)[sl])
        rec = self._radii_twin(nz).record_radii(fields, land, np.arange(n))
        y = rec["yout"].reshape(3, nz, n)
        # The forecast keeps the radii in its binary32 state arrays (woof.core.tempo.gfs_radiation_radii writes
        # tempo_gfs_radii's result into state.effc/effi/effs) and its radiation reads them from there, so the
        # radiation of the window reads the twin's binary64 radii rounded the same way.  The rounding carries
        # no derivative (the tangent and the adjoint of the radii pass through it unchanged).  THE BREAKAGE THIS
        # PREVENTS (60 km x1.163842, 2 Dec 2026): with the unrounded radii the window's longwave heating
        # differed from the forecast's in 109,338 of the 139,122 columns holding cloud water or ice (and in 9 of
        # the 24,720 without), by up to 1.1e-7 of its largest value, and every later field with it.
        self.radii = {name: cp.ascontiguousarray(y[i].astype(cp.float32).astype(cp.float64))
                      for i, (_, name) in enumerate(RADII)}
        self._radii_rec = (rec, th, pii, p, atm_c["exner"], nz, n)

    def _radii_tl(self, d_pool, datm_c: dict, dscal_c: dict) -> None:
        if getattr(self, "_radii_rec", None) is None or d_pool is None:
            return
        cp = _cp()
        from woof.core import constants as K
        from woof.ad.gfs_v17.radiation.step import RADII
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
        ydot = self._radii_twin(nz).tl(rec, xdot).reshape(3, nz, n)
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
        rec, th, pii, p, ex, nz, n = self._radii_rec
        ex = cp.asarray(ex, cp.float64)
        ybar = cp.zeros((3 * nz, n), cp.float64)
        for i, (_, name) in enumerate(RADII):
            if name in a_pool:
                ybar[i * nz:(i + 1) * nz] = a_pool[name]
                a_pool[name][...] = 0.0
        xbar = self._radii_twin(nz).adj(rec, ybar)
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
    def _record_chunk(self, k: int, atm_c: dict, scal_c: dict, pool: dict, dt: float):
        """Run StepPhysicsOperator.forward_step on one chunk with ``pool`` as its carried GFS fields; returns
        (tendencies, objects recorded for this step, the pool fields to carry)."""
        self._host_step(pool, k, dt)
        lists = ("step_twins", "step_rad_twins", "step_rad_snaps", "step_mp_twins", "step_atm", "step_scal",
                 "step_gfs_after")
        for name in lists:
            setattr(self, name, [])
        self.persistent_fields = pool
        init = self.pool_init_fn
        self.pool_init_fn = (lambda _a, _s: pool) if k == 0 else None
        whole = self._chunk_views(int(atm_c["temperature"].shape[-1]))
        radii_before = getattr(self, "radii", None)
        self._record_radii(k, atm_c, scal_c, dt)
        try:
            tend = C.StepPhysicsOperator.forward_step(self, k, atm_c, scal_c, dt)
        finally:
            self.pool_init_fn = init
            if getattr(self, "_radii_rec", None) is not None:
                self.radii = radii_before
            for name, value in whole.items():
                setattr(self, name, value)
        recorded = {name: getattr(self, name)[-1] for name in lists}
        carry = dict(self.persistent_fields)
        for name in lists:
            setattr(self, name, [])
        self.persistent_fields = {}
        return tend, recorded, carry

    def _chunk_pool(self, k: int, c: int, sl: slice, cols: np.ndarray) -> dict:
        if k == 0 and not self.keep and self.ck_pool and c < len(self.ck_pool[0]):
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
        if k == 0 and self.start_time is not None:
            # GfsV17Host.phase_one at kdt 1: the mean interface pressures over the whole mesh, a pure sigma
            pi = cp.asarray(atm["p_interface"], cp.float64)
            self.sigma = cp.asnumpy(pi.mean(axis=1) / pi[0].mean())
        if self.keep:
            self.ck_atm.append(_to_host(atm))
            self.ck_scal.append(_to_host(scal))
            self.ck_pool.append([])
        for c, sl in enumerate(column_chunks(ncol, self.chunk_cols)):
            self.chunk_slice = sl
            cols = np.arange(ncol, dtype=np.int64)[sl]
            atm_c = {n: _cols_of(v, ncol, sl) for n, v in atm.items()}
            scal_c = {n: _cols_of(v, ncol, sl) for n, v in scal.items()}
            pool = self._chunk_pool(k, c, sl, cols)
            if self.keep:
                self.ck_pool[k].append(_shared_with_first(_to_host(pool), self.ck_pool[0][c] if k else None))
            tend, _recorded, carry = self._record_chunk(k, atm_c, scal_c, pool, dt)
            for name, value in tend.items():
                if name not in out:
                    out[name] = cp.zeros(value.shape[:-1] + (ncol,), dtype=value.dtype)
                out[name][..., sl] = value
            self.carried[c] = _to_host(carry)
            if self.runs_after_microphysics():
                # the atmosphere fields the host's step after the microphysics reads as phase one left them
                from woof.ad.gfs_v17.after_microphysics import ATMOSPHERE_READS
                after = _recorded["step_gfs_after"].fields
                self.after_atm[c] = _to_host({name: after[name] for name in ATMOSPHERE_READS if name in after})
            del tend, _recorded, carry, pool, atm_c, scal_c
            release_card()
        self.peak_carried_bytes = max(self.peak_carried_bytes, nbytes(self.carried))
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
        if self.keep:
            while len(self.ck_mp) <= k:
                self.ck_mp.append([])
            self.ck_mp[k] = []
        for c, sl in enumerate(column_chunks(self.ncol, self.chunk_cols)):
            atm = _to_card(self.after_atm.pop(c))
            pool = _to_card(self.carried[c])
            pool.update(atm)
            sfc = {name: _cols_of(cp.asarray(v), self.ncol, sl) for name, v in surface.items()}
            snap = self._after_mp().record(pool, sfc, kdt=int(k) + 1, dt=float(dt), keep=self.keep)
            if self.keep:
                self.ck_mp[k].append(_tree_to_host(snap))
            for name in atm:
                pool.pop(name, None)
            self.carried[c] = _to_host(pool)
            del atm, pool, sfc, snap
            release_card()
        self.peak_carried_bytes = max(self.peak_carried_bytes, nbytes(self.carried))
        self.checkpoint_bytes = nbytes([self.ck_atm, self.ck_scal, self.ck_pool, self.ck_mp])
        self.seconds["record"] += time.perf_counter() - t0

    def after_microphysics_tl(self, k: int, dsurface, d_pool, dt: float):
        if not self.runs_after_microphysics():
            return d_pool
        cp = _cp()
        t0 = time.perf_counter()
        pools = d_pool if isinstance(d_pool, dict) else {}
        for c, sl in enumerate(column_chunks(self.ncol, self.chunk_cols)):
            snap = _tree_to_card(self.ck_mp[k][c])
            dp = _pool_to_card(pools.get(c))
            if dp is None:
                from woof.ad.gfs_v17.pool import DerivPool
                dp = DerivPool(snap["shapes"])
            ds = {name: _cols_of(cp.asarray(v), self.ncol, sl) for name, v in (dsurface or {}).items()}
            self._after_mp().tl(snap, dp, ds)
            pools[c] = _pool_to_host(dp)
            del snap, dp, ds
            release_card()
        self.seconds["tl"] += time.perf_counter() - t0
        return pools

    def after_microphysics_ad(self, k: int, a_pool, dt: float):
        if not self.runs_after_microphysics() or not isinstance(a_pool, dict):
            return None, a_pool
        cp = _cp()
        t0 = time.perf_counter()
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
            a_pool[c] = _pool_to_host(ap)
            del ap, asfc
            release_card()
        self.seconds["ad"] += time.perf_counter() - t0
        return (out or None), a_pool

    def _replay(self, k: int, c: int, sl: slice, dt: float):
        """Re-record step ``k`` of chunk ``c`` from its checkpoint: the same inputs through the same forward."""
        t0 = time.perf_counter()
        ncol = self.ncol
        atm_c = {n: _cols_of(cp_v, ncol, sl) for n, cp_v in _to_card(self.ck_atm[k]).items()}
        scal_c = {n: _cols_of(cp_v, ncol, sl) for n, cp_v in _to_card(self.ck_scal[k]).items()}
        pool = _to_card(self.ck_pool[k][c])
        _tend, recorded, _carry = self._record_chunk(k, atm_c, scal_c, pool, dt)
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
            pools[c] = _pool_to_host(dp)
            self._install({name: {} for name in ("step_twins", "step_rad_twins", "step_rad_snaps", "step_mp_twins",
                                                 "step_atm", "step_scal", "step_gfs_after")})
            del dtend, dp, datm_c, dscal_c
            release_card()
            self.seconds["tl"] += time.perf_counter() - t0
        return out, pools

    def ad_step(self, k: int, atend: dict, a_pool, dt: float):
        cp = _cp()
        ncol = self.ncol
        pools = a_pool if isinstance(a_pool, dict) else {}
        release_card()   # the dynamics engine's blocks, before the physics replays
        aatm: dict[str, Any] = {}
        ascal: dict[str, Any] = {}
        for c, sl in enumerate(column_chunks(ncol, self.chunk_cols)):
            self.chunk_slice = sl
            self._install(self._replay(k, c, sl, dt))
            t0 = time.perf_counter()
            atend_c = {n: _cols_of(v, ncol, sl) for n, v in atend.items()}
            aa, asc, ap = C.StepPhysicsOperator.ad_step(self, k, atend_c, _pool_to_card(pools.get(c)), dt)
            self._radii_ad(ap, aa, asc)   # the radiation's adjoint of TEMPO's radii, back to the column state
            self._radii_rec = None
            self._zero_reset(ap)      # the transpose of the reset: nothing before it reaches the fields it sets
            for src, dst in ((aa, aatm), (asc, ascal)):
                for name, value in src.items():
                    if name not in dst:
                        dst[name] = cp.zeros(value.shape[:-1] + (ncol,), dtype=value.dtype)
                    dst[name][..., sl] = value
            pools[c] = _pool_to_host(ap)
            self._install({name: {} for name in ("step_twins", "step_rad_twins", "step_rad_snaps", "step_mp_twins",
                                                 "step_atm", "step_scal", "step_gfs_after")})
            del aa, asc, ap, atend_c
            release_card()
            self.seconds["ad"] += time.perf_counter() - t0
        return aatm, ascal, pools


class Window(C.CoupledGfsV17Adjoint):
    """The coupled window with checkpointed, chunked physics, plus a plain forward from a nudged start."""

    def __init__(self, dycore, phys_geom, prep_geom, scalar_names, physics_op: WindowPhysics, *, dt: float,
                 prec: str = "f32"):
        super().__init__(dycore, phys_geom, prep_geom, scalar_names, physics_op, dt=dt, prec=prec)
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
        return E.NativeCompiledAdjointEngine(
            use_fast_gather=True, cells_on_edge=m.cells_on_edge,
            edges_on_cell=m.edges_on_cell, n_edges_on_cell=m.n_edges_on_cell, max_edges=int(m.edges_on_cell.shape[1]),
            edges_on_vertex=m.edges_on_vertex, vertex_degree=int(m.edges_on_vertex.shape[1]), precision=self.prec,
            pointer_tables=True, **words)

    def _new_tl_engine(self):
        release_card()
        return self._watch(super()._new_tl_engine())

    def run_ad(self, xbar_N: Mapping[str, Any]) -> dict[str, Any]:
        """CoupledGfsV17Adjoint.run_ad, the same three reverses in the same order, with the adjoint state, the
        tendencies' adjoint and the prep's result kept on the host between them (binary64), so the card holds one
        reverse at a time. THE BREAKAGE THIS PREVENTS: at 60 km the dynamics' reverse ran out of a 32 GB card with
        the binary64 adjoint state of the whole mesh held on it three times over (1 Dec)."""
        cp = _cp()
        from .compiled import engine as E
        from .compiled.dycore import PROG_KEYS
        host = lambda a: cp.asnumpy(a).astype(np.float64, copy=False)
        xbar = {k: np.asarray(cp.asnumpy(xbar_N[k]) if isinstance(xbar_N[k], cp.ndarray) else xbar_N[k],
                              dtype=np.float64).copy() for k in PROG_KEYS}
        a_pool = self._pool_seed()
        a_rate = None
        phase2 = getattr(self, "phase2", None)
        lagged_in = getattr(self, "lagged_in", [])
        for k in reversed(range(self.nsteps)):
            # (0) the step after the microphysics, then phase two (TEMPO), reversed, when the step has them: the
            # pool's adjoint of what step k+1's land surface read -> TEMPO's surface adjoints; the adjoint after
            # phase two, those and the adjoint of the lagged heating it made -> the adjoint of the post-dynamics state
            if phase2 is not None:
                a_surface, a_pool = self.physics_op.after_microphysics_ad(k, a_pool, self.dt)
                mid = self._phase2_ad(k, xbar, a_rate, a_surface)
                del a_surface
                xbar = {key: host(v) for key, v in mid.items()}
                del mid
                release_card()
            memlog(f"step {k}: before the dynamics reverse")
            # (1) the dynamics and external tendency reverse (with the lagged heating the step took)
            E.restore_dycore_state(self.dycore, self.state_snaps[k], rebuild_saved=True)
            ext_dev = {f: cp.asarray(h, dtype=cp.float32) for f, h in self.ext_tables[k].items()}
            diabatic = lagged_in[k] if k < len(lagged_in) else None
            dyn_words = {"diabatic": diabatic} if phase2 is not None else {}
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
                memlog(f"step {k}: after the dynamics taped forward", eng_d)
                out_arrs = E.dycore_state_arrays(self.dycore, include_saved=True)
                for key in PROG_KEYS:
                    if key in out_arrs:
                        eng_d.add_grad(out_arrs[key], cp.asarray(xbar[key]))
                eng_d.reverse_all()
                xbar_dyn = {}
                for key in PROG_KEYS:
                    g = eng_d.grad_view(in_handles[key], create=False)
                    xbar_dyn[key] = host(g) if g is not None else np.zeros(in_arrs[key].shape, np.float64)
                atend = {}
                for f, ext_arr in ext_dev.items():
                    g = eng_d.grad_view(ext_handles[f], create=False)
                    atend[C.EXT_TO_TEND_KEY[f]] = host(g) if g is not None else np.zeros(ext_arr.shape, np.float64)
                a_rate = None
                if diab_handle is not None:
                    g = eng_d.grad_view(diab_handle, create=False)
                    a_rate = host(g) if g is not None else None
            del ext_dev, in_arrs, out_arrs
            release_card()
            memlog(f"step {k}: after the dynamics reverse")
            # (2) the physics reverse (column chunks; each chunk's slice goes to the card)
            aatm, ascal, a_pool = self.physics_op.ad_step(k, atend, a_pool, self.dt)
            del atend
            memlog(f"step {k}: after the physics reverse")
            # (3) the prep reverse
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
                a_temp = cp.asarray(aatm["temperature"])
                eng_p.add_grad(prepared.th_p, a_temp * prepared.pi_p.astype(cp.float64))
                eng_p.add_grad(prepared.pi_p, cp.asarray(aatm["exner"]) + a_temp * prepared.th_p.astype(cp.float64))
                del a_temp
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
        return {k: cp.asarray(v) for k, v in xbar.items()}

    def record_forward(self, nsteps: int):
        from .compiled import engine as E
        E.restore_dycore_state(self.dycore, self.x0, rebuild_saved=True)
        self.physics_op.reset(keep=True)
        return super().record_forward(nsteps)

    def forward_from(self, x: Mapping[str, np.ndarray], nsteps: int,
                     carried_out: dict | None = None) -> dict[str, np.ndarray]:
        """The window's forward from the start ``x`` (a snapshot of the dycore state), keeping nothing; the dycore
        is left at the window's recorded start afterwards.  ``carried_out`` (gates): filled with this forward's
        GFS pool at its end, {chunk: host fields}."""
        cp = _cp()
        from .compiled import engine as E
        E.restore_dycore_state(self.dycore, x, rebuild_saved=True)
        op: WindowPhysics = self.physics_op
        kept = (op.keep, op.ck_atm, op.ck_scal, op.ck_pool, dict(op.carried), op.sigma,
                getattr(self, "_lagged", None))
        op.keep = False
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
            cp.cuda.Stream.null.synchronize()
            end = E.snapshot_dycore_state(self.dycore)
            if carried_out is not None:
                carried_out.update(op.carried)
        finally:
            op.keep, op.ck_atm, op.ck_scal, op.ck_pool, op.carried, op.sigma, self._lagged = kept
            E.restore_dycore_state(self.dycore, self.x0, rebuild_saved=True)
        return end


"""The resident FORCE (ring coupling, the parent step from device memory, one CUDA graph) on a card.

Against the eager loop it replaces (window coupling, by-value parent step, launch by launch): the same
rolling tables word for word, on every FORCE (eager, capture, replays) and under a parent step that
changes between FORCEs, with the parent arena poisoned so a read outside the coupled ring shows.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from conftest import requires_gpu

from test_nest_coupler import _DeviceState, _State, _clock, _run

pytestmark = [requires_gpu, pytest.mark.gpu]


@pytest.fixture(autouse=True)
def _default_paths(monkeypatch):
    """Take the default (fast numerics) paths without switching the process's numerics.

    The battery runs strict numerics (tests/conftest.py), where these paths stand down.  Switching
    the mode inside the process would leave kernels compiled in one mode for later tests of the other,
    so the tests read the mode as fast only where these paths ask; every kernel compiles with the
    same options in both arms of each comparison.
    """
    from woof import numerics
    monkeypatch.setattr(numerics, "is_strict", lambda: False)


def _kinds(coupler):
    from woof.core.preflight import nest_field_kinds
    return tuple(nest_field_kinds(coupler.child_node.cfg.run))


def _random_state(host, rng):
    for name in ("u", "v", "w", "thp", "php", "qv"):
        value = getattr(host, name)
        value[...] = rng.normal(0.0, 3.0, value.shape).astype(np.float32)
    host.mup[...] = rng.normal(0.0, 300.0, host.mup.shape).astype(np.float32)
    host.mub2d[...] = rng.uniform(60000.0, 90000.0, host.mub2d.shape).astype(np.float32)
    host.msft[...] = rng.uniform(0.95, 1.05, host.msft.shape).astype(np.float32)
    host.msfu[...] = rng.uniform(0.95, 1.05, host.msfu.shape).astype(np.float32)
    host.msfv[...] = rng.uniform(0.95, 1.05, host.msfv.shape).astype(np.float32)
    host.msfv_inv = np.float32(1.0) / host.msfv


def _pair(cp, *, parent_shape=(80, 72), child_shape=(120, 105), start=(14, 12), seed=3):
    """A resident parent and a 3:1 child whose footprint is wide enough to ring."""
    from woof.core.nest import NestCoupler

    rng = np.random.default_rng(seed)
    prun = _run(*parent_shape, nested=False, grid_id=1)
    crun = _run(*child_shape, nested=True, grid_id=2)
    hp, hc = _State(prun, moisture_fields=("qv",)), _State(crun, moisture_fields=("qv",))
    _random_state(hp, rng)
    _random_state(hc, rng)
    pcfg = SimpleNamespace(grid_id=1, parent_id=0, parent_grid_ratio=1,
                           i_parent_start=1, j_parent_start=1, run=prun)
    ccfg = SimpleNamespace(grid_id=2, parent_id=1, parent_grid_ratio=3,
                           i_parent_start=start[0], j_parent_start=start[1], run=crun)
    parent = SimpleNamespace(cfg=pcfg, state=_DeviceState(hp, cp),
                             clock=_clock(1, 0, step_ticks=3, dt=9.0, advanced=True))
    child_clock = _clock(2, 1, step_ticks=1, dt=3.0)
    child_clock.prepare_step()
    child = SimpleNamespace(cfg=ccfg, state=_DeviceState(hc, cp), parent=parent,
                            clock=child_clock)
    coupler = NestCoupler(child)
    coupler._bind_geometry()
    return coupler, parent, child


def _eager_tables(cp, coupler, child, dt):
    """The eager loop's tables for every kind, copied out of the rolling slots."""
    from woof.core.nest import _STAGGER
    from woof.core.nest_interp import bdy_interp1
    run = child.cfg.run
    out = {}
    for kind in _kinds(coupler):
        tables = coupler._rolling_out(kind)
        bdy_interp1(coupler._coupled_parent_field(kind),
                    coupler._coupled_child_field(kind, frame=True),
                    coupler.registrations[_STAGGER.get(kind, "m")],
                    parent_dt_fp32=dt, parent_interval_ticks=3,
                    spec_zone=run.spec_zone, relax_zone=run.relax_zone,
                    spec_bdy_width=run.spec_bdy_width, out=tables)
        out[kind] = {side: tuple(cp.asnumpy(a).copy() for a in pair)
                     for side, pair in tables.items()}
    return out


def _resident_tables(cp, coupler, child, dt):
    coupler.child_node.parent.clock = SimpleNamespace(
        dt_fp32=np.float32(dt), step_ticks=3, ticks=3, step_count=1, spec=None)
    # Poison the parent arena: a donor the ring left uncoupled reads NaN.
    coupler._scratch("nest_parent_field")[...] = np.float32(np.nan)
    fields = {}
    coupler._force_resident(child, _kinds(coupler), fields)
    cp.cuda.get_current_stream().synchronize()
    out = {}
    for kind in _kinds(coupler):
        name = {"t": "theta", "ph": "phi"}.get(kind, kind)
        out[kind] = {side: tuple(cp.asnumpy(a).copy() for a in pair)
                     for side, pair in fields[name].items()}
    return out


def _assert_same(got, want):
    for kind, sides in want.items():
        for side, pair in sides.items():
            for g, w, what in zip(got[kind][side], pair, ("value", "tendency")):
                np.testing.assert_array_equal(
                    g.view(np.uint32), w.view(np.uint32), err_msg=f"{kind}/{side}/{what}")


def test_resident_force_rings_the_parent_window():
    """The ring is narrower than the window for every kind of this footprint."""
    cp = pytest.importorskip("cupy")
    coupler, _parent, _child = _pair(cp)
    assert set(_kinds(coupler)) >= {"u", "v", "w", "t", "ph", "mu"}
    rings = {kind: coupler._force_ring_width(kind) for kind in _kinds(coupler)}
    assert all(r is not None and 3 <= r for r in rings.values()), rings
    from woof.core.nest import parent_footprint_window
    j0, j1, i0, i1 = parent_footprint_window(coupler.child_node.cfg)
    assert all(2 * r < min(j1 - j0, i1 - i0) for r in rings.values()), rings


@pytest.mark.parametrize("ring", [True, False])
def test_resident_force_writes_the_eager_words_on_every_force(monkeypatch, ring):
    """Both enumerations: the ring (forced here; production takes it on wide footprints) and the window."""
    cp = pytest.importorskip("cupy")
    from woof.ingest import lateral_bc
    monkeypatch.setattr(lateral_bc, "RING_WORK_FACTOR", 10**6 if ring else 0)
    coupler, parent, child = _pair(cp)
    assert coupler._resident_force_eligible(child, _kinds(coupler))
    for step, dt in enumerate((9.0, 8.25, 10.5, 9.75, 7.5)):
        resident = _resident_tables(cp, coupler, child, dt)
        eager = _eager_tables(cp, coupler, child, dt)
        _assert_same(resident, eager)
        # Move the state so each FORCE interpolates new air.
        parent.state.u += cp.float32(0.5 + step)
        child.state.thp -= cp.float32(0.125)
    assert coupler.force_graph_captures == 1
    assert coupler.force_graph_replays == 3


def test_new_operands_are_forced_eagerly_before_a_new_capture():
    cp = pytest.importorskip("cupy")
    coupler, parent, child = _pair(cp)
    for dt in (9.0, 9.0, 9.0):
        _resident_tables(cp, coupler, child, dt)
    assert (coupler.force_graph_captures, coupler.force_graph_replays) == (1, 1)
    parent.state.u = parent.state.u.copy()          # a restored carrier: new memory
    eager = _eager_tables(cp, coupler, child, 9.0)
    _assert_same(_resident_tables(cp, coupler, child, 9.0), eager)
    assert (coupler.force_graph_captures, coupler.force_graph_replays) == (1, 1)
    _assert_same(_resident_tables(cp, coupler, child, 9.0), eager)
    assert coupler.force_graph_captures == 2


def test_the_eager_loop_keeps_the_proof_modes_and_observers(monkeypatch):
    cp = pytest.importorskip("cupy")
    from woof import numerics
    from woof.core import launch_observer
    coupler, _parent, child = _pair(cp)
    assert coupler._resident_force_eligible(child, _kinds(coupler))
    monkeypatch.setattr(launch_observer, "OBSERVER", lambda *a, **k: None)
    assert not coupler._resident_force_eligible(child, _kinds(coupler))
    monkeypatch.setattr(launch_observer, "OBSERVER", None)
    monkeypatch.setattr(numerics, "is_strict", lambda: True)
    assert not coupler._resident_force_eligible(child, _kinds(coupler))


def test_fast_interp_moves_the_tendency_only_within_binary32_rounding(monkeypatch):
    """GPUWM_NEST_FAST_INTERP (opt-in): contracted SINT and a binary32 1/cdt."""
    cp = pytest.importorskip("cupy")
    from woof.core import regional_speed
    from woof.core.nest_interp import fast_interp_enabled
    coupler, _parent, child = _pair(cp)
    plain = _resident_tables(cp, coupler, child, 9.0)
    monkeypatch.setenv("GPUWM_NEST_FAST_INTERP", "1")
    monkeypatch.setattr(regional_speed, "_resolve_mode", lambda numerics_mode=None: "fast")
    assert fast_interp_enabled()
    fast = _resident_tables(cp, coupler, child, 9.0)
    moved = 0
    for kind, sides in plain.items():
        for side, (value, tendency) in sides.items():
            np.testing.assert_array_equal(fast[kind][side][0], value)    # VALUE is the child itself
            np.testing.assert_allclose(fast[kind][side][1], tendency,
                                       rtol=2e-5, atol=2e-5 * float(np.abs(tendency).max()))
            moved += int((fast[kind][side][1] != tendency).sum())
    assert moved > 0
    monkeypatch.setattr(regional_speed, "_resolve_mode", lambda numerics_mode=None: "strict")
    with pytest.raises(ValueError, match="strict"):
        fast_interp_enabled()


def test_the_ring_is_taken_only_where_it_is_cheaper_than_the_window():
    cp = pytest.importorskip("cupy")
    from woof.ingest import lateral_bc
    calls = []
    real = lateral_bc.get_kernel

    class Recorder:
        def __init__(self, name):
            self.name = name

        def __call__(self, *a):
            calls.append(self.name)

    coupler, parent, _child = _pair(cp)
    out = coupler._scratch("nest_parent_field").reshape(-1)[:parent.state.thp.size].reshape(parent.state.thp.shape)
    import woof.core.lbc_nest_units as units
    orig_units = units.get_kernel
    try:
        lateral_bc.get_kernel = lambda unit, name, *a: Recorder(name)
        units.get_kernel = lambda name: Recorder(name)
        lateral_bc.couple_nest_field(parent.state, "t", out=out, window=(0, 60, 0, 60), ring_width=13)
        lateral_bc.couple_nest_field(parent.state, "t", out=out, window=(0, 60, 0, 60), ring_width=2)
    finally:
        lateral_bc.get_kernel = real
        units.get_kernel = orig_units
    assert calls == ["couple_nest_field_window", "couple_nest_field_ring"]

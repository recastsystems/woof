"""WOOF_ACOUSTIC_GRAPH (opt-in, experimental): each RK stage's acoustic
substeps replayed as one captured CUDA graph (dycore._replay_acoustic_graph).

The switch is off by default.  With it on, whole steps are word for word the
steps without it, every device array of the state included; a stage is
captured the second time its operands are seen and replayed after that; a
rebound array (a restart replacing u_pp) is a new signature and never
reaches the old graph; a launch observer or an open boundary turns it off.
"""

from __future__ import annotations

import dataclasses
import gc
import hashlib
import weakref

import numpy as np
import pytest

from conftest import requires_gpu


def test_switch_is_off_by_default(monkeypatch):
    from woof.core import dycore

    monkeypatch.delenv("WOOF_ACOUSTIC_GRAPH", raising=False)
    assert not dycore._env_flag("WOOF_ACOUSTIC_GRAPH")
    for off in ("0", "off", "false", ""):
        monkeypatch.setenv("WOOF_ACOUSTIC_GRAPH", off)
        assert not dycore._env_flag("WOOF_ACOUSTIC_GRAPH")


def test_graph_key_tells_apart_what_a_launch_bakes_in():
    from woof.core.dycore import _graph_key

    assert _graph_key(np.float32(0.0)) != _graph_key(np.float32(-0.0))
    assert _graph_key(np.float32(1.0)) != _graph_key(np.float64(1.0))
    assert _graph_key(np.int32(3)) == _graph_key(np.int32(3))
    assert _graph_key(0.0) != _graph_key(-0.0)
    assert _graph_key(True) != _graph_key(1)
    assert _graph_key((128, 1, 1)) != _graph_key((256, 1, 1))
    marker = object()
    assert _graph_key(marker) == _graph_key(marker) != _graph_key(object())


def _snapshot(state, cp):
    arrays = {k: v for k, v in vars(state).items() if isinstance(v, cp.ndarray)}
    arrays.update({"scratch/" + k: v for k, v in state._scratch.items()})
    rows = {}
    for name, array in sorted(arrays.items()):
        host = np.ascontiguousarray(cp.asnumpy(array))
        rows[name] = (host.dtype.str, host.shape,
                      hashlib.sha256(host.tobytes()).hexdigest())
    return rows


def _run(monkeypatch, cp, switch, steps=5, rebind_at=3, observer=False):
    # cp comes from the calling test, so only the card tests carry the gpu
    # marker (tests/conftest.py _cupy_scope marks a whole module whose
    # helpers import cupy).
    from woof.core import dycore, launch_observer
    from woof.verify.npref import random_acoustic_state

    monkeypatch.setenv("WOOF_ACOUSTIC_GRAPH", "1" if switch else "0")
    if observer:
        monkeypatch.setattr(launch_observer, "OBSERVER", lambda *a, **k: None)
    stream = cp.cuda.Stream(non_blocking=True)
    rounds, cache_rows = [], []
    with stream:
        state, cfg = random_acoustic_state(
            seed=1282, nz=20, ny=30, nx=36, moist=True, msf_amp=0.06,
            f_amp=0.0001, hill_height=65.0, hybrid_opt=2)
        cfg = dataclasses.replace(cfg, dt=1.5, moist_cq=True, emdiv=0.1,
                                  time_step_sound=4)
        state.qv.fill(np.float32(0.008))
        state.qc.fill(np.float32(0.00002))
        stale = None
        for step in range(1, steps + 1):
            if step == rebind_at:
                stale = state.u_pp
                state.u_pp = stale.copy()
                assert state.u_pp.data.ptr != stale.data.ptr
                stale.fill(np.nan)
            dycore.step(state, cfg)
            stream.synchronize()
            entries = dycore._ACOUSTIC_GRAPHS.get(state, {})
            cache_rows.append({k: entry[1] for k, entry in entries.items()})
            rounds.append(_snapshot(state, cp))
        if stale is not None:
            assert bool(cp.all(cp.isnan(stale)))
        ref = weakref.ref(state)
        del state
    gc.collect()
    return rounds, cache_rows, ref() is None


@pytest.mark.gpu
@requires_gpu
def test_graph_steps_are_word_for_word_the_plain_steps(monkeypatch):
    import cupy as cp

    from woof.core import dycore

    plain, plain_cache, _ = _run(monkeypatch, cp, switch=False)
    assert all(not row for row in plain_cache)
    graph, graph_cache, released = _run(monkeypatch, cp, switch=True)
    for step, (a, b) in enumerate(zip(plain, graph), 1):
        differing = [k for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]
        assert not differing, f"step {step}: {differing}"
    # Step 1 sees each stage's operands (eager), step 2 captures, then the
    # u_pp rebind at step 3 is a new signature (eager), step 4 captures it,
    # step 5 replays the same graphs.
    stages = sorted(graph_cache[0])
    assert stages == [0, 1, 2]
    assert all(graph_cache[0][s] is None for s in stages)
    assert all(graph_cache[1][s] is not None for s in stages)
    assert all(graph_cache[2][s] is None for s in stages)
    assert all(graph_cache[3][s] is not None for s in stages)
    assert all(graph_cache[4][s] is graph_cache[3][s] for s in stages)
    assert released and len(dycore._ACOUSTIC_GRAPHS) == 0


@pytest.mark.gpu
@requires_gpu
def test_launch_observer_turns_the_graph_off(monkeypatch):
    import cupy as cp

    _, cache, _ = _run(monkeypatch, cp, switch=True, steps=3, rebind_at=0,
                       observer=True)
    assert all(entry is None for row in cache for entry in row.values())
    assert all(not row for row in cache)


@pytest.mark.gpu
@requires_gpu
def test_open_boundary_turns_the_graph_off(monkeypatch):
    import cupy as cp

    from woof.core import dycore
    from woof.verify.npref import random_acoustic_state

    monkeypatch.setenv("WOOF_ACOUSTIC_GRAPH", "1")
    state, cfg = random_acoustic_state(seed=7, nz=12, ny=16, nx=20)
    cfg = dataclasses.replace(cfg, open_x=True, emdiv=0.01, time_step_sound=4)
    for _ in range(2):
        dycore.step(state, cfg)
    cp.cuda.get_current_stream().synchronize()
    assert not dycore._ACOUSTIC_GRAPHS.get(state)

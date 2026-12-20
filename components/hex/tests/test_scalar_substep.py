"""woof.hex.scalar_substep: the scalar transport takes N sub-steps when its vertical Courant number passes 1.

CPU: the plan's window (density from the step's start to its end, a 1/N schedule), the switch and the cases that keep
one transport step. GPU (marked): the Courant count against a hand computation, and a step at or under 1 asks for 1.
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex import scalar_substep as S
from woof.hex.integration import RKSchedule


@pytest.fixture(autouse=True)
def _fast_numerics(monkeypatch):
    """The battery runs strict (tests/conftest.py). Sub-steps are on by default only under fast numerics, the door's
    default, so these tests run fast; the strict test below sets strict itself."""
    from woof.hex import numerics
    monkeypatch.setattr(numerics, "_mode", "fast")


def test_one_substep_hands_back_the_steps_own_arrays():
    rho0, rho1 = np.ones((3, 4), np.float32), np.full((3, 4), 2.0, np.float32)
    sched = RKSchedule.from_mpas(360.0, order=3, acoustic_substeps=6, dynamics_splits=1)
    a, b, s = S.SubstepPlan().window(0, rho0, rho1, sched)
    assert a is rho0 and b is rho1 and s is sched


def test_n_substeps_walk_the_density_and_split_the_step():
    rho0, rho1 = np.ones((3, 4), np.float32), np.full((3, 4), 4.0, np.float32)
    sched = RKSchedule.from_mpas(360.0, order=3, acoustic_substeps=6, dynamics_splits=1)
    plan = S.SubstepPlan(count=3, needed=3)
    windows = [plan.window(i, rho0, rho1, sched) for i in range(3)]
    assert windows[0][0] is rho0 and windows[-1][1] is rho1
    np.testing.assert_allclose(windows[0][1], 2.0)
    np.testing.assert_allclose(windows[1][0], 2.0)
    np.testing.assert_allclose(windows[1][1], 3.0)
    np.testing.assert_allclose(windows[2][0], 3.0)
    for _, _, s in windows:
        assert s.full_timestep == pytest.approx(120.0)
        assert [st.large_timestep for st in s.stages] == pytest.approx([t.large_timestep / 3 for t in sched.stages])
        assert [st.stage for st in s.stages] == [1, 2, 3]
    assert sum(w[2].full_timestep for w in windows) == pytest.approx(360.0)


def test_the_switch_and_the_cases_that_keep_one_step(monkeypatch):
    sched = RKSchedule.from_mpas(360.0, order=3, acoustic_substeps=6, dynamics_splits=1)
    monkeypatch.delenv(S.ENV, raising=False)
    assert S.enabled()
    regional = SimpleNamespace(regional_v841=object(), halo_exchanger_v841=None)
    assert S.plan(regional, None, None, None, sched).count == 1
    ranks = SimpleNamespace(regional_v841=None, halo_exchanger_v841=object())
    assert S.plan(ranks, None, None, None, sched).count == 1
    monkeypatch.setenv(S.ENV, "0")
    assert not S.enabled()
    assert S.plan(SimpleNamespace(regional_v841=None, halo_exchanger_v841=None), None, None, None, sched).count == 1
    monkeypatch.setenv(S.ENV, "sometimes")
    with pytest.raises(ValueError, match=S.ENV):
        S.enabled()


def test_strict_numerics_moves_scalars_once_a_step_as_native_does(monkeypatch):
    """Strict numerics is the proof mode: native MPAS-A v8.4.2 never sub-steps its scalars. With sub-steps on, the
    60 km mesoscale_reference strict run (GFS 2024-05-21 00Z) differed from CPU MPAS-A at 1 h in 134,387,813 words;
    off, in none. WOOF_HEX_SCALAR_SUBSTEP=1 still asks for them; fast numerics keeps them on by default."""
    from woof.hex import numerics
    sched = RKSchedule.from_mpas(360.0, order=3, acoustic_substeps=6, dynamics_splits=1)
    one_card = SimpleNamespace(regional_v841=None, halo_exchanger_v841=None)
    monkeypatch.delenv(S.ENV, raising=False)
    monkeypatch.setattr(numerics, "_mode", "strict")
    assert not S.enabled()
    assert S.plan(one_card, None, None, None, sched).count == 1
    assert S.install(SimpleNamespace(regional_v841=None, halo_exchanger_v841=None)).startswith(f"{S.ENV}=0")
    monkeypatch.setenv(S.ENV, "1")
    assert S.enabled()
    monkeypatch.delenv(S.ENV)
    monkeypatch.setattr(numerics, "_mode", "fast")
    assert S.enabled()


@pytest.mark.gpu
def test_the_courant_count_matches_the_formula():
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception:
        pytest.skip("no card")
    nlev, nc, dt = 4, 5, 360.0
    rdzw = np.array([1 / 100.0, 1 / 200.0, 1 / 300.0, 1 / 400.0])
    rho0 = np.full((nlev, nc), 1.0, np.float32)
    rho1 = np.full((nlev, nc), 1.1, np.float32)
    ww = np.zeros((nlev + 1, nc), np.float32)
    assert S.substeps_needed(cp, cp.asarray(ww), cp.asarray(rho0), cp.asarray(rho1), rdzw, dt) == 1
    ww[2, 3] = 0.5        # layer 1 (dz 200 m) and layer 2 (dz 300 m) of cell 3
    want = math.ceil(dt * (1 / 200.0) * 0.5 / 1.0)   # 0.9 -> 1
    assert S.substeps_needed(cp, cp.asarray(ww), cp.asarray(rho0), cp.asarray(rho1), rdzw, dt) == max(1, want)
    ww[1, 0] = -2.09      # layer 0 (dz 100 m): 360 * 2.09 / 100 = 7.52 -> 8
    assert S.substeps_needed(cp, cp.asarray(ww), cp.asarray(rho0), cp.asarray(rho1), rdzw, dt) == 8
    ww[1, 0] = np.nan
    assert S.substeps_needed(cp, cp.asarray(ww), cp.asarray(rho0), cp.asarray(rho1), rdzw, dt) == S.MAX_SUBSTEPS + 1


@pytest.mark.gpu
@pytest.mark.parametrize("nlev,ncells", [(55, 163_842), (127, 40_962), (3, 7)])
def test_the_folded_count_is_the_per_cell_kernels_maximum(nlev, ncells):
    """The one-launch maximum (0.7.6) against the 0.7.5 kernel's (layer, cell) words and their maximum, at the 60 km L55
    and 120 km L127 shapes: winds that need 1 to past the cap, NaNs, empty and negative densities. Equal integers each
    time, so the forecast's sub-step plan is unchanged."""
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception:
        pytest.skip("no card")
    rng = np.random.default_rng(nlev * 1000 + ncells)
    rdzw = 1.0 / np.linspace(20.0, 900.0, nlev)
    rho0 = rng.uniform(0.05, 1.3, (nlev, ncells)).astype(np.float32)
    rho1 = (rho0 * rng.uniform(0.98, 1.02, (nlev, ncells))).astype(np.float32)
    for scale in (0.0, 0.01, 0.4, 3.0, 40.0):
        ww = (rng.standard_normal((nlev + 1, ncells)) * scale).astype(np.float32)
        cases = [(ww, rho0)]
        if scale == 0.4:
            bad = ww.copy()
            bad[rng.integers(0, nlev + 1), rng.integers(0, ncells)] = np.nan
            cases.append((bad, rho0))
            dry = rho0.copy()
            dry[rng.integers(0, nlev), rng.integers(0, ncells)] = 0.0
            dry[rng.integers(0, nlev), rng.integers(0, ncells)] = -1.0
            cases.append((ww, dry))
        for w, r in cases:
            args = (cp.asarray(w), cp.asarray(r), cp.asarray(rho1), rdzw, 360.0)
            per_cell = S.substeps_needed_per_cell(cp, *args)
            assert S.substeps_needed(cp, *args) == int(per_cell.max().get())


def test_a_watched_forward_keeps_one_step(monkeypatch):
    from woof.core import launch_observer
    monkeypatch.delenv(S.ENV, raising=False)
    monkeypatch.setattr(launch_observer, "OBSERVER", lambda *a, **k: None)
    sched = RKSchedule.from_mpas(360.0, order=3, acoustic_substeps=6, dynamics_splits=1)
    plan = S.plan(SimpleNamespace(regional_v841=None, halo_exchanger_v841=None), None, None, None, sched)
    assert plan.count == 1 and "observer" in plan.reason


# The default step's sub-stepping transport (woof.hex.scalar_substep.substep_transport), with a stand-in transport.

class _Out:
    def __init__(self, scalars):
        self.scalars = scalars


def _recording_native(log):
    def native(*args, **kwargs):
        log.append((args, dict(kwargs)))
        old, stage, r0, r1, dt = args[2], args[3], args[4], args[5], args[8]
        return _Out(stage + dt * (r1 - r0).sum() + kwargs["rk_step"] + 0.001 * old)
    return native


def _driver_calls(transport, n_stage_args):
    """Drive ``transport`` the way cuda_driver.py's global loop does: stage 1 gets a copy of the start scalars,
    each later stage gets the previous stage's ``.scalars``."""
    outer, rho0, rho1, uh, ww = n_stage_args
    stage = outer.copy()
    out = None
    for rk, dt in ((1, 120.0), (2, 180.0), (3, 360.0)):
        out = transport(None, None, outer, stage, rho0, rho1, uh, ww, dt, rk_step=rk,
                        config_split_dynamics_transport=True, rdzw=np.ones(2), halo_exchange=None)
        stage = out.scalars
    return out


def _arrays():
    outer = np.arange(6, dtype=np.float32).reshape(2, 3)
    rho0 = np.ones((2, 3), np.float32)
    rho1 = np.full((2, 3), 1.5, np.float32)
    return outer, rho0, rho1, np.zeros(4), np.zeros((3, 3), np.float32)


def test_at_or_under_one_the_three_calls_are_the_drivers_own(monkeypatch):
    monkeypatch.delenv(S.ENV, raising=False)
    direct, held = [], []
    args = _arrays()
    want = _driver_calls(_recording_native(direct), args)
    got = _driver_calls(S.substep_transport(_recording_native(held), SimpleNamespace(), need_fn=lambda *a: 1,
                                            copy=np.copy), args)
    np.testing.assert_array_equal(got.scalars, want.scalars)
    assert len(held) == len(direct) == 3
    for (a, k), (b, j) in zip(direct, held):
        assert k.keys() == j.keys() and all(k[x] is j[x] or k[x] == j[x] for x in k if x != "rdzw")
        assert a[8] == b[8] and a[2] is b[2] and a[4] is b[4] and a[5] is b[5]
        np.testing.assert_array_equal(a[3], b[3])


def test_past_one_the_three_calls_run_n_times_on_the_density_window(monkeypatch):
    monkeypatch.delenv(S.ENV, raising=False)
    log = []
    counter = SimpleNamespace()
    outer, rho0, rho1, uh, ww = _arrays()
    _driver_calls(S.substep_transport(_recording_native(log), counter, need_fn=lambda *a: 3, copy=np.copy),
                  (outer, rho0, rho1, uh, ww))
    assert len(log) == 9
    assert [k["rk_step"] for _, k in log] == [1, 2, 3] * 3
    assert [a[8] for a, _ in log] == pytest.approx([40.0, 60.0, 120.0] * 3)
    starts = [a[4] for a, _ in log[::3]]
    ends = [a[5] for a, _ in log[::3]]
    assert starts[0] is rho0 and ends[-1] is rho1
    np.testing.assert_allclose(ends[0], 1 + 0.5 / 3, rtol=1e-6)
    np.testing.assert_allclose(starts[1], ends[0], rtol=1e-6)
    assert log[0][0][2] is outer
    for i in (1, 2):       # each round starts from the last round's result
        prev = log[3 * i - 1]
        np.testing.assert_array_equal(log[3 * i][0][2], log[3 * i][0][3])
        assert log[3 * i][0][2] is not outer
    assert counter._scalar_substep_steps == 1 and counter._scalar_substep_max == 3


def test_regional_ranks_switch_off_and_a_watched_forward_go_straight_through(monkeypatch):
    from woof.core import launch_observer
    monkeypatch.delenv(S.ENV, raising=False)
    log = []
    t = S.substep_transport(_recording_native(log), SimpleNamespace(), need_fn=lambda *a: 4, copy=np.copy)
    outer, rho0, rho1, uh, ww = _arrays()
    base = dict(config_split_dynamics_transport=True, rdzw=np.ones(2))
    t(None, None, outer, outer, rho0, rho1, uh, ww, 360.0, rk_step=3, config_apply_lbcs=True, halo_exchange=None, **base)
    t(None, None, outer, outer, rho0, rho1, uh, ww, 120.0, rk_step=1, halo_exchange=object(), **base)
    monkeypatch.setenv(S.ENV, "0")
    t(None, None, outer, outer, rho0, rho1, uh, ww, 120.0, rk_step=1, halo_exchange=None, **base)
    monkeypatch.delenv(S.ENV)
    monkeypatch.setattr(launch_observer, "OBSERVER", lambda *a, **k: None)
    t(None, None, outer, outer, rho0, rho1, uh, ww, 120.0, rk_step=1, halo_exchange=None, **base)
    assert len(log) == 4


def test_a_stage_out_of_order_is_refused(monkeypatch):
    monkeypatch.delenv(S.ENV, raising=False)
    t = S.substep_transport(_recording_native([]), SimpleNamespace(), need_fn=lambda *a: 1, copy=np.copy)
    outer, rho0, rho1, uh, ww = _arrays()
    base = dict(config_split_dynamics_transport=True, rdzw=np.ones(2), halo_exchange=None)
    with pytest.raises(RuntimeError, match="earlier stages"):
        t(None, None, outer, outer, rho0, rho1, uh, ww, 360.0, rk_step=3, **base)
    t(None, None, outer, outer, rho0, rho1, uh, ww, 120.0, rk_step=1, **base)
    with pytest.raises(RuntimeError, match="not its next stage"):
        t(None, None, outer, outer, rho0, rho1, uh, ww, 360.0, rk_step=3, config_apply_lbcs=True, **base)


def test_install_refuses_regional_ranks_and_the_switch(monkeypatch):
    monkeypatch.delenv(S.ENV, raising=False)
    assert "regional" in S.install(SimpleNamespace(regional_v841=object(), halo_exchanger_v841=None))
    assert "several cards" in S.install(SimpleNamespace(regional_v841=None, halo_exchanger_v841=object()))
    monkeypatch.setenv(S.ENV, "0")
    assert "not installed" in S.install(SimpleNamespace(regional_v841=None, halo_exchanger_v841=None))


def test_the_pinned_driver_file_is_the_audited_file():
    """cuda_driver.py is the file the full-step shadow audited (woof.hex.cuda_fullstep_lts_shadow.NATIVE_DRIVER_SHA256).
    woof also pins it for the gfs_v17 derivative; a moved pin there is one log line, not a refusal."""
    import hashlib
    from pathlib import Path
    import woof.hex
    from woof.hex.cuda_fullstep_lts_shadow import NATIVE_DRIVER_SHA256
    path = Path(woof.hex.__file__).resolve().parent / "cuda_driver.py"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == NATIVE_DRIVER_SHA256


@pytest.mark.gpu
def test_gpu_courant_max_exact_counts_from_1_to_cap():
    """REVIEW 6: exercises every exact count 1..cap (especially count == 2) so mutating best > 1 -> best > 2 fails."""
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception:
        pytest.skip("no card")
    nlev, nc, dt = 4, 16, 100.0
    rdzw = np.full(nlev, 1.0 / 100.0, np.float64)  # dt * rdzw == 1.0
    rho0 = cp.ones((nlev, nc), dtype=cp.float32)
    rho1 = cp.ones((nlev, nc), dtype=cp.float32)
    for expected in range(1, S.MAX_SUBSTEPS + 2):
        ww = np.zeros((nlev + 1, nc), dtype=np.float32)
        if expected > 1:
            # Courant = |ww| * 1.0 / 1.0 -> ceil((expected - 0.5) / 1.0) == expected
            ww[2, 5] = np.float32(expected - 0.5)
        got = S.substeps_needed(cp, cp.asarray(ww), rho0, rho1, rdzw, dt)
        assert got == expected, f"expected {expected}, got {got}"


def test_an_exact_run_takes_one_transport_step_unless_the_user_said_otherwise(monkeypatch):
    from woof.hex import scalar_substep as ss
    monkeypatch.setenv(ss.ENV, "")      # unset as the switch reads it; teardown puts back the worker's own value
    assert ss.enabled()
    assert ss.follow_native_exact() is True
    assert not ss.enabled()
    monkeypatch.setenv(ss.ENV, "1")
    assert ss.follow_native_exact() is False and ss.enabled()


def test_the_forecast_door_follows_native_in_exact_mode():
    import inspect
    from woof.hex import forecast_door
    source = inspect.getsource(forecast_door)
    assert 'if getattr(native_config, "mode", None) == "exact":' in source and "follow_native_exact()" in source


class _HostArray(np.ndarray):
    def get(self):
        return np.asarray(self)


def _host_cp(device, kernel):
    """A stand-in for CuPy on the host: the sub-step planner's own Python runs, the launch is ``kernel``."""
    def ones(shape, dtype):
        return np.ones(shape, dtype).view(_HostArray)

    module = SimpleNamespace(get_function=lambda name: kernel)
    return SimpleNamespace(float32=np.float32, float64=np.float64, int32=np.int32, ndarray=np.ndarray,
                           asarray=lambda a, dtype=None: np.asarray(a, dtype=dtype), ones=ones,
                           empty=lambda shape, dtype: np.empty(shape, dtype).view(_HostArray),
                           RawModule=lambda code: module,
                           cuda=SimpleNamespace(runtime=SimpleNamespace(getDevice=lambda: device)))


def test_two_callers_on_one_card_each_read_their_own_maximum():
    """Review item 14: the folded maximum was one int32 per card, shared by every caller, so a second plan on the same
    card between the first one's launch and its read-back handed the first caller the second's count. Here the second
    plan runs inside the first one's launch: the first must still read its own 5, not the second's 2."""
    nlev, ncells, device = 3, 4, 97          # a device number no real-card test uses, so the kernel cache is ours
    rho = np.ones((nlev, ncells), np.float32)
    rdzw = np.ones(nlev)
    calls = []

    def kernel(grid, block, args):
        ww, out = args[0], args[-1]
        count = int(ww[0, 0])
        calls.append(count)
        out[0] = max(int(out[0]), count)
        if count == 5:                      # the first launch has folded its 5; the second plans before it reads back
            second = np.full((nlev + 1, ncells), 2.0, np.float32)
            assert S.substeps_needed(cp, second, rho, rho, rdzw, 1.0) == 2

    cp = _host_cp(device, kernel)
    try:
        first = np.full((nlev + 1, ncells), 5.0, np.float32)
        assert S.substeps_needed(cp, first, rho, rho, rdzw, 1.0) == 5
        assert calls == [5, 2]
    finally:
        S._MAX_KERNEL.pop(device, None)
        getattr(S, "_MAX_OUT", {}).pop(device, None)


def test_the_per_cell_reference_checks_the_rdzw_length_as_the_fold_does():
    """Review item 13: :func:`substeps_needed` refuses an rdzw whose length is not the density's level count;
    :func:`substeps_needed_per_cell`, the reference it is held to, launched with it and read past the array."""
    nlev, ncells, device = 3, 4, 98
    rho = np.ones((nlev, ncells), np.float32)
    ww = np.zeros((nlev + 1, ncells), np.float32)
    launched = []
    cp = _host_cp(device, lambda grid, block, args: launched.append(args))
    try:
        for call in (S.substeps_needed, S.substeps_needed_per_cell):
            with pytest.raises(ValueError, match="rdzw has 2 levels, density 3"):
                call(cp, ww, rho, rho, np.ones(nlev - 1), 1.0)
        assert launched == []
    finally:
        S._MAX_KERNEL.pop(device, None)
        S._KERNEL.pop(device, None)


@pytest.mark.parametrize("needs", [(1, 3), (1, 1)])
def test_ranks_use_largest_owned_count_and_publish_each_transport(monkeypatch, needs):
    """One quiet partition and one convective partition, then both quiet on the same exchangers."""
    from concurrent.futures import ThreadPoolExecutor
    from woof.hex.partition_samehost_v841 import SameHostHaloExchanger
    from woof.hex.mpasphys.samehost_v842 import ThreadComm

    monkeypatch.delenv(S.ENV, raising=False)
    comms = ThreadComm.world(2)

    class Wire:
        def exchange(self, rank, label, fields):
            if label.endswith(":D"):
                # The old time level for a repeated pass must carry the just-published halo.
                fields[0][1][:, -1] = 77

    def rank_run(rank):
        table = SimpleNamespace(rank=rank, n_local_cells=3, n_owned_cells=2)
        exchange = SameHostHaloExchanger(table, Wire(), expected_sequence="DDDEEDPA")
        exchange.scalar_comm = comms[rank]
        counter = SimpleNamespace(config=SimpleNamespace(config_dt=360.0), halo_exchanger_v841=exchange)
        outer, r0, r1, uh, ww = _arrays()
        outer[:, -1] = 77
        seen, agreed = [], []

        def native(*a, **kw):
            if kw["rk_step"] == 3:
                for part in range(2):
                    exchange.round_fct_scale(a[2], a[2], part=part, parts=2)
            seen.append((kw["rk_step"], a[8], a[4][0, 0], a[5][0, 0], a[2][0, -1]))
            return _Out(a[3] + 1)

        def count(*a):
            assert a[-1] == 360.0
            return needs[rank] if step == 1 else 1

        advance = S.substep_transport(native, counter, need_fn=count, copy=np.copy)
        for step in (1, 2):
            exchange.begin_step(step)
            stage = outer.copy()
            for rk, dt in enumerate((120.0, 180.0, 360.0), 1):
                exchange.round_transport(stage)
                stage = advance(None, None, outer, stage, r0, r1, uh, ww, dt,
                                config_split_dynamics_transport=True, rdzw=np.ones(2),
                                halo_exchange=exchange, rk_step=rk).scalars
            exchange.round_transport(stage)
            exchange._round("P", [])
            exchange._round("A", [])
            exchange.end_step()
            agreed.append(stage[0, 0])
        return seen, agreed

    with ThreadPoolExecutor(2) as pool:
        answers = list(pool.map(rank_run, range(2)))
    n = max(needs)
    assert answers[0] == answers[1]
    seen, agreed = answers[0]
    assert agreed == [3 * n, 3]
    for i in range(n):
        left, right = S.density_window(i, n, *_arrays()[1:3])
        for j, dt in enumerate((120.0, 180.0, 360.0)):
            assert seen[3 * i + j] == (j + 1, dt / n, left[0, 0], right[0, 0], 77)
    assert len(seen) == 3 * (n + 1)


@pytest.mark.gpu
def test_courant_excludes_halo_with_full_stride():
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception:
        pytest.skip("no card")
    rho = cp.ones((59, 87505), dtype=cp.float32)
    ww = cp.zeros((60, 87505), dtype=cp.float32)
    ww[:, 85383:] = 7
    ww[58, 85382] = 2
    assert S.substeps_needed(cp, ww, rho, rho, cp.ones(59), 1, owned_cells=85383) == 2
    assert S.substeps_needed(cp, ww, rho, rho, cp.ones(59), 1) == 7


@pytest.mark.gpu
def test_donor_outflow_counts_all_faces_for_both_planners(monkeypatch):
    """Each donor loses 0.75 vertically and 0.5 horizontally in a unit step."""
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception:
        pytest.skip("no card")
    monkeypatch.delenv(S.ENV, raising=False)
    # A periodic strip with one incoming and one outgoing edge per cell.
    cells, levels = 256130, 59
    edges = cp.arange(cells, dtype="i4")
    mesh = SimpleNamespace(
        n_edges_on_cell=cp.full(cells, 2, "i4"),
        edges_on_cell=cp.stack((edges, (edges-1) % cells), axis=1),
        cells_on_cell=cp.stack(((edges+1) % cells, (edges-1) % cells), axis=1),
        cells_on_edge=cp.stack((edges, (edges+1) % cells), axis=1),
        edge_sign_on_cell=cp.tile(cp.asarray([1, -1], dtype="f4"), (cells, 1)),
        dv_edge=cp.ones(cells, "f4"), area_cell=cp.ones(cells, "f4"))
    rho = cp.ones((levels, cells), "f4")
    ww = cp.zeros((levels+1, cells), "f4")
    ww[20:22] = .75
    uh = cp.full_like(rho, .5)
    rd = cp.ones(levels, "f4")
    driver = SimpleNamespace(atmosphere=SimpleNamespace(mesh=mesh, vertical=SimpleNamespace(rdzw=rd)),
                             config=SimpleNamespace(config_dt=1., config_monotonic=True))
    schedule = RKSchedule.from_mpas(1., order=2, acoustic_substeps=4)
    calls = []

    def tracer(*a, **kw):
        calls.append(a[8])
        return _Out(a[3])

    advance = S.substep_transport(tracer, driver)
    q = cp.zeros_like(rho)
    for rk in schedule.stages:
        advance(mesh, None, q, q, rho, rho, uh, ww, rk.large_timestep,
                config_split_dynamics_transport=True, rk_step=rk.stage,
                config_monotonic=True, config_positive_definite=False, rdzw=rd)
    assert calls == [.25, .25, .5] * 2
    assert S.plan(driver, ww, rho, rho, schedule, uh=uh).count == 2
    # Inflow is never counted. With one outgoing vertical flux of 0.5 the bound is exactly one.
    ww[20:22] = .5
    assert S.plan(driver, ww, rho, rho, schedule, uh=-uh).count == 1
    # Opposite signs on the two interfaces are two simultaneous vertical losses.
    ww[20] = -.75
    uh.fill(0.)
    assert S.plan(driver, ww, rho, rho, schedule, uh=uh).count == 2


def test_arwen_rank_installs_transport_when_binding_exchange(monkeypatch):
    from woof.hex.cuda_driver import CudaDryDycoreDriver, advance_scalar_transport_cuda_v841
    from woof.hex.drivers.samehost_rank_group_v841 import op_setup_exchange

    monkeypatch.delenv(S.ENV, raising=False)
    driver = object.__new__(CudaDryDycoreDriver)
    ctx = SimpleNamespace(table=SimpleNamespace(rank=0), transport=object(), scalar_comm=object(),
                          stack={"driver": driver, "interior_edge_mask": None})
    op_setup_exchange(ctx, physics_rounds="DDDEDPA", regional=False)
    step = driver._step_device_v841.__func__
    installed = step.__globals__["advance_scalar_transport_cuda_v841"]
    assert getattr(installed, "native", None) is advance_scalar_transport_cuda_v841
    assert ctx.exchanger.scalar_comm is ctx.scalar_comm

"""Multi-card async HealthLedger polling and async pinned CFL reads.

Verifies:
1. Parent ``HealthLedger.poll()`` propagates asynchronously to attached child
   rank ledgers without blocking ``cp.asnumpy``, preserves each rank ledger's
   pinned non-blocking compute stream, and reuses pinned host memory.
2. Fault / NaN injection on rank 1 in a 2-rank ``RankedRun`` is caught
   deterministically (0% missed faults) both via async ``poll()`` and at
   ``drain()`` / ``checkpoint_store()`` / ``close()`` boundaries, with zero
   per-step blocking ``step_ledger.drain()`` inside ``execute_experiment``.
3. Multi-card ``finish_wrf_cfl_domain_step`` + ``take_wrf_cfl`` uses
   non-blocking per-device CFL streams and reusable pinned host rows (zero
   serial ``cp.asnumpy``), returning the exact same ``(vert, horiz)`` floats,
   identical adaptive ``dt`` sequence, and ``0.000e+00`` SHA-256 bit-exact
   state words as synchronous ``cp.asnumpy`` CFL reads.
4. Strict numerics and restart parity stay ``0.000e+00`` bit-identical on
   2-rank runs.
5. ``choose_transports`` keeps NVLink/NVSwitch P2P across NUMA nodes.
"""

from __future__ import annotations

from dataclasses import replace
import gc
import hashlib
import inspect
import threading

import numpy as np
import pytest

from conftest import requires_gpu


@pytest.fixture(autouse=True)
def _release_pools():
    yield
    gc.collect()
    try:
        import cupy as cp
        cp.get_default_memory_pool().free_all_blocks()
    except Exception:
        pass


def _cards():
    import cupy as cp
    return (0, 1) if cp.cuda.runtime.getDeviceCount() >= 2 else (0, 0)


def _store_digests(store: dict) -> dict[str, str]:
    return {
        k: hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()
        for k, v in sorted(store.items())
    }


def test_choose_transports_uses_nvlink_peer_across_numa_nodes():
    from tilestream.ranks import choose_transports

    devices = (0, 1)
    peers = {(0, 1): True, (1, 0): True}
    nodes = {0: 0, 1: 1}
    nvlink = {(0, 1): {"type": "nvlink"}, (1, 0): {"type": "nvlink"}}
    paths_nv = choose_transports(devices, "auto", peers, nodes=nodes,
                                 links=nvlink, hip=False)
    assert paths_nv[(0, 1)] == "peer" and paths_nv[(1, 0)] == "peer"

    paths_pcie = choose_transports(devices, "auto", peers, nodes=nodes,
                                   links=None, hip=False)
    assert paths_pcie[(0, 1)] == "staged" and paths_pcie[(1, 0)] == "staged"


@pytest.mark.gpu
@requires_gpu
def test_parent_poll_propagates_to_rank_children_on_pinned_streams(monkeypatch):
    import cupy as cp
    from woof.core.health_ledger import DeferredHealthError, HealthLedger

    cards = _cards()
    streams = []
    children = []
    parent = HealthLedger(label="parent")
    for rank, dev in enumerate(cards):
        with cp.cuda.Device(dev):
            s = cp.cuda.Stream(non_blocking=True)
            streams.append(s)
            with s:
                child = HealthLedger(label=f"rank {rank}", stream=s)
            parent.attach(child)
            children.append(child)

    # Record healthy statuses on both rank streams
    for rank, (dev, s, child) in enumerate(zip(cards, streams, children)):
        with cp.cuda.Device(dev), s:
            child.record("microphysics", cp.zeros(1, dtype=cp.uint32),
                         lambda f, r=rank: (_ for _ in ()).throw(
                             FloatingPointError(f"rank {r} flagged {f:#x}")))

    # poll() from the caller thread (legacy default stream) must:
    # (a) never call blocking cp.asnumpy,
    # (b) poll every child on its pinned non-blocking compute stream,
    # (c) reuse pinned host buffers across polls.
    with monkeypatch.context() as scoped:
        scoped.setattr(cp, "asnumpy",
                       lambda *a, **k: pytest.fail("poll() must not call cp.asnumpy"))
        parent.poll()
        assert all(c.polls == 1 for c in children)
        assert all(c._poll_stream is s for c, s in zip(children, streams))
        pinned_ids = [id(c._pinned_mem) for c in children]
        assert all(c._pinned_mem is not None for c in children)

        # Synchronize rank streams so the first pending copy completes, then
        # inject a fault ONLY on rank 1 and poll twice to confirm async detection.
        for dev, s in zip(cards, streams):
            with cp.cuda.Device(dev):
                s.synchronize()
        parent.poll()  # retires clean snapshot
        assert all(c._pending is None for c in children)

        with cp.cuda.Device(cards[1]), streams[1]:
            children[1].record(
                "microphysics", cp.asarray([0x4], dtype=cp.uint32),
                lambda flags: (_ for _ in ()).throw(
                    FloatingPointError(f"rank 1 NaN fault {flags:#x}")))
        parent.poll()  # queues async pinned D2H for rank 1
        assert [id(c._pinned_mem) for c in children] == pinned_ids
        with cp.cuda.Device(cards[1]):
            streams[1].synchronize()
        with pytest.raises(DeferredHealthError, match="rank 1 NaN fault 0x4"):
            parent.poll()
    parent.drain()


@pytest.mark.gpu
@requires_gpu
def test_rank1_injected_fault_caught_deterministically_with_async_poll(monkeypatch):
    import cupy as cp
    from woof import numerics
    from woof.core import health_ledger, streaming
    from woof.core.devices import DeviceOptions
    from woof.core.health_ledger import DeferredHealthError
    from tilestream.ranks_gate import config, fixture, make_ranked

    monkeypatch.setattr(numerics, "_mode", "fast")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")

    cfg = config(96, 80, 12, rung="lean")
    state, bundle = fixture(cfg)
    del state
    options = DeviceOptions(count=2, ids=_cards())
    streamed = make_ranked(bundle, cfg, streaming.ranked_decision(cfg, options),
                           options, None, "threads")
    run = streamed.tiled_run

    orig_read = health_ledger.read_status
    injected = [False]

    def sick_rank1_read(status, *, site, describe):
        if (not injected[0] and site == "microphysics"
                and threading.current_thread().name.startswith("rank-1")):
            injected[0] = True
            status[0] = 1
        return orig_read(status, site=site, describe=describe)

    monkeypatch.setattr(health_ledger, "read_status", sick_rank1_read)
    ledger = health_ledger.HealthLedger(label="async-rank1-test")
    try:
        with health_ledger.deferring(ledger):
            streamed(None, run.cfg)
        assert injected[0], "rank-1 microphysics site did not run"
        assert len(ledger._children) == 2
        # Steady-step poll queues async pinned copy on both rank ledgers without blocking.
        with monkeypatch.context() as scoped:
            scoped.setattr(cp, "asnumpy",
                           lambda *a, **k: pytest.fail("poll() called blocking cp.asnumpy"))
            ledger.poll()
        # Synchronize rank 1 compute stream and verify next poll() catches it,
        # OR drain() catches it: 0% missed faults!
        with cp.cuda.Device(run.devices[1]):
            run.compute_streams[1].synchronize()
        with pytest.raises(DeferredHealthError, match="RAINNC"):
            ledger.poll()
        # Cleared after raise; subsequent drain is clean.
        ledger.drain()
    finally:
        run.close()


@pytest.mark.gpu
@requires_gpu
def test_ranked_drain_refuses_undrained_rank1_fault(monkeypatch):
    from woof import numerics
    from woof.core import health_ledger, streaming
    from woof.core.devices import DeviceOptions
    from woof.core.health_ledger import DeferredHealthError
    from tilestream.ranks_gate import config, fixture, make_ranked

    monkeypatch.setattr(numerics, "_mode", "fast")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")

    cfg = config(96, 80, 12, rung="lean")
    state, bundle = fixture(cfg)
    del state
    options = DeviceOptions(count=2, ids=_cards())
    streamed = make_ranked(bundle, cfg, streaming.ranked_decision(cfg, options),
                           options, None, "threads")
    run = streamed.tiled_run
    orig_read = health_ledger.read_status

    def sick_rank1_read(status, *, site, describe):
        if site == "microphysics" and threading.current_thread().name.startswith("rank-1"):
            status[0] = 1
        return orig_read(status, site=site, describe=describe)

    monkeypatch.setattr(health_ledger, "read_status", sick_rank1_read)
    ledger = health_ledger.HealthLedger(label="direct-drain-test")
    try:
        with health_ledger.deferring(ledger):
            streamed(None, run.cfg)
        with pytest.raises(DeferredHealthError, match="RAINNC"):
            run.drain()
    finally:
        run.close()


@pytest.mark.gpu
@requires_gpu
def test_multicard_async_cfl_matches_sync_word_for_word_and_no_blocking_asnumpy(monkeypatch):
    import cupy as cp
    from woof import numerics
    from woof.core import dycore, streaming
    from woof.core.cfl_inventory import fold_cfl_words, WRF_CFL_SLOTS
    from woof.core.devices import DeviceOptions
    from tilestream.ranks_gate import config, fixture, make_ranked

    monkeypatch.setattr(numerics, "_mode", "fast")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")

    cfg = replace(config(96, 80, 12, rung="lean"), radt_minutes=5.0)
    gid = int(cfg.grid_id)

    def run_adaptive_series(*, use_sync_reference: bool):
        dycore.reset_wrf_cfl_recording()
        dycore.enable_wrf_cfl_recording()
        state, bundle = fixture(cfg)
        del state
        options = DeviceOptions(count=2, ids=_cards())
        streamed = make_ranked(bundle, cfg, streaming.ranked_decision(cfg, options),
                               options, None, "threads")
        run = streamed.tiled_run
        cfl_series = []
        dt_series = []
        cur_dt = float(cfg.dt)
        try:
            for step_i in range(6):
                cur_cfg = replace(cfg, dt=cur_dt)
                streamed(None, cur_cfg)
                if use_sync_reference:
                    # Reference synchronous cp.asnumpy read of the exact same slot
                    run.sync_all()
                    calls = dycore._wrf_cfl_bank("_WRF_CFL_CALLS")[gid]
                    slot = ((calls - 1) // 3) % WRF_CFL_SLOTS
                    rows = []
                    for dev_buf in dycore._wrf_cfl_buffers(gid):
                        with cp.cuda.Device(dev_buf.device.id):
                            rows.append(cp.asnumpy(dev_buf[slot]))
                    words = rows[0] if len(rows) == 1 else fold_cfl_words(rows)
                    vert = float(np.uint32(words[0]).view(np.float32))
                    horiz = float(np.uint32(words[3]).view(np.float32))
                else:
                    # Async path: finish_wrf_cfl_domain_step already prefetched pinned D2H;
                    # take_wrf_cfl must NOT call cp.asnumpy!
                    assert gid in dycore._wrf_cfl_bank("_WRF_CFL_PENDING")
                    with monkeypatch.context() as scoped:
                        scoped.setattr(cp, "asnumpy",
                                       lambda *a, **k: pytest.fail("take_wrf_cfl called blocking cp.asnumpy"))
                        vert, horiz = dycore.take_wrf_cfl(gid)
                cfl_series.append((vert, horiz))
                # Deterministic adaptive dt rule driven by measured CFL
                max_cfl = max(vert, horiz)
                if max_cfl < 0.5:
                    cur_dt = round(min(2.0, cur_dt * 1.15), 4)
                else:
                    cur_dt = round(max(0.5, cur_dt * 0.85), 4)
                dt_series.append(cur_dt)
            run.drain()
            digests = _store_digests(run.store)
            return cfl_series, dt_series, digests
        finally:
            run.close()
            dycore.reset_wrf_cfl_recording()

    sync_cfl, sync_dts, sync_digests = run_adaptive_series(use_sync_reference=True)
    async_cfl, async_dts, async_digests = run_adaptive_series(use_sync_reference=False)

    assert async_cfl == sync_cfl, f"CFL mismatch: {async_cfl} vs {sync_cfl}"
    assert async_dts == sync_dts, f"dt sequence mismatch: {async_dts} vs {sync_dts}"
    differing = [k for k in sorted(set(sync_digests) | set(async_digests))
                 if sync_digests.get(k) != async_digests.get(k)]
    assert not differing, f"state arrays diverged: {differing}"


@pytest.mark.gpu
@requires_gpu
def test_strict_numerics_and_restart_parity_2rank_async_health_cfl(monkeypatch):
    """Strict numerics dry/dycore 2-rank run with async health + async CFL
    stays 0.000e+00 identical across uninterrupted vs checkpoint-restart."""
    import copy
    from woof import numerics
    from woof.core import dycore, health_ledger, streaming
    from woof.core.devices import DeviceOptions
    from tilestream import multigpu
    from tilestream.ranks_gate import fixture, make_ranked

    monkeypatch.setattr(numerics, "_mode", "strict")
    monkeypatch.setenv("GPUWM_NUMERICS", "strict")

    cfg = replace(
        multigpu.forced_config(64, 48, 12),
        moist=False, mp_physics=0, bl_pbl_physics=0, sf_sfclay_physics=0,
        sf_surface_physics=0, ra_physics=0, cu_physics=0, km_opt=0,
        km_opt_zero_acknowledgement='no-horizontal-mixing-operator-v1',
        dt=1.0, time_step_sound=4, use_adaptive_time_step=True,
    )
    dts = (1.0, 1.1, 1.2, 0.95, 1.05, 1.15)
    options = DeviceOptions(count=2, ids=_cards())
    decision = streaming.ranked_decision(cfg, options)

    def run_uninterrupted():
        dycore.reset_wrf_cfl_recording()
        dycore.enable_wrf_cfl_recording()
        state, bundle = fixture(cfg)
        del state
        streamed = make_ranked(bundle, cfg, decision, options, None, "threads")
        run = streamed.tiled_run
        ledger = health_ledger.HealthLedger(label="strict-uninterrupted")
        cfls = []
        try:
            for dt in dts:
                with health_ledger.deferring(ledger):
                    streamed(None, replace(cfg, dt=dt))
                ledger.poll()
                cfls.append(dycore.take_wrf_cfl(int(cfg.grid_id)))
            ledger.drain()
            run.drain()
            return cfls, _store_digests(run.store)
        finally:
            run.close()
            dycore.reset_wrf_cfl_recording()

    def run_with_restart():
        dycore.reset_wrf_cfl_recording()
        dycore.enable_wrf_cfl_recording()
        state, bundle = fixture(cfg)
        del state
        streamed1 = make_ranked(bundle, cfg, decision, options, None, "threads")
        run1 = streamed1.tiled_run
        ledger1 = health_ledger.HealthLedger(label="strict-leg1")
        cfls = []
        try:
            for dt in dts[:3]:
                with health_ledger.deferring(ledger1):
                    streamed1(None, replace(cfg, dt=dt))
                ledger1.poll()
                cfls.append(dycore.take_wrf_cfl(int(cfg.grid_id)))
            ledger1.drain()
            run1.drain()
            # Snapshot checkpoint store + scalars for leg 2
            ckpt_store = {k: np.array(v, copy=True) for k, v in run1.store.items()}
            ckpt_scalars = copy.deepcopy(run1.scalars)
        finally:
            run1.close()
            dycore.reset_wrf_cfl_recording()

        # Leg 2 from checkpoint
        from tilestream import gather
        pinned_store = {k: gather.pinned_empty(v.shape, v.dtype) for k, v in ckpt_store.items()}
        for k, v in ckpt_store.items():
            pinned_store[k][...] = v
        bundle2 = copy.copy(bundle)
        bundle2.store = pinned_store
        bundle2.scalars = ckpt_scalars

        dycore.enable_wrf_cfl_recording()
        streamed2 = make_ranked(bundle2, replace(cfg, dt=dts[3]), decision, options, None, "threads")
        run2 = streamed2.tiled_run
        ledger2 = health_ledger.HealthLedger(label="strict-leg2")
        try:
            for dt in dts[3:]:
                with health_ledger.deferring(ledger2):
                    streamed2(None, replace(cfg, dt=dt))
                ledger2.poll()
                cfls.append(dycore.take_wrf_cfl(int(cfg.grid_id)))
            ledger2.drain()
            run2.drain()
            return cfls, _store_digests(run2.store)
        finally:
            run2.close()
            dycore.reset_wrf_cfl_recording()

    cfl_full, dig_full = run_uninterrupted()
    cfl_rst, dig_rst = run_with_restart()
    assert cfl_full == cfl_rst, f"strict restart CFL mismatch: {cfl_full} vs {cfl_rst}"
    differing = [k for k in sorted(set(dig_full) | set(dig_rst))
                 if dig_full.get(k) != dig_rst.get(k)]
    assert not differing, f"strict restart state diverged: {differing}"


@pytest.mark.gpu
@requires_gpu
def test_execute_experiment_2rank_polls_async_and_catches_rank1_fault(monkeypatch):
    """Full executor loop on 2-rank RankedRun: zero per-step blocking
    step_ledger.drain() inside on_step, yet a rank-1 fault is never published
    to history/checkpoint and raises DeferredHealthError."""
    from datetime import datetime
    import cupy as cp
    from woof import numerics
    from woof.core import health_ledger, streaming
    from woof.core.devices import DeviceOptions
    from woof.core.health_ledger import DeferredHealthError
    from woof.core.model import execute_experiment
    from woof.experiment import DomainConfig, ExperimentConfig, ProjectionConfig, VerticalConfig
    from woof.verify.cases.nest_ideal_common import assemble_idealized_tree
    from tilestream.ranks_gate import config, fixture, make_ranked

    monkeypatch.setattr(numerics, "_mode", "fast")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")

    cfg = replace(
        config(96, 80, 12, rung="lean"),
        dt=1.0, run_seconds=2.0, output_interval_s=2.0,
        use_adaptive_time_step=False,
    )
    from woof.core.clock import build_schedule, resolve_clock
    from woof.core.model import DomainNode, ExperimentState, ModelRuntimeStatus

    state, bundle = fixture(cfg)
    options = DeviceOptions(count=2, ids=_cards())
    streamed = make_ranked(bundle, cfg, streaming.ranked_decision(cfg, options),
                           options, None, "threads")
    run = streamed.tiled_run

    domain = DomainConfig(
        grid_id=1, parent_id=0, i_parent_start=1, j_parent_start=1,
        parent_grid_ratio=1, parent_time_step_ratio=1,
        history_interval_s=2.0, run=cfg, time_step=1,
    )
    exp = ExperimentConfig(
        name="ranked_async_health_exec",
        start_time=datetime(2026, 10, 16, 9),
        run_seconds=2.0,
        vertical=VerticalConfig((), 0.0, 1, 0.2),
        projection=ProjectionConfig("lambert", 35.0, -97.0, 30.0, 60.0, -97.0),
        feedback=0,
        restart_interval_s=2.0,
        domains=(domain,),
    )
    calendar = resolve_clock(exp, lbc_interval_s=3600.0)
    node = DomainNode(domain, None, state, calendar.clocks()[1], None, [], None)
    model = ExperimentState(node, {1: node}, build_schedule(exp, calendar), None, "a" * 64)
    model._runtime_status = ModelRuntimeStatus()
    model._resumed = False
    model._resume_committed_history_grid_ids = frozenset()
    model._scratch_arena = model._dycore_state_workspace = model._io_manager = None
    model._last_checkpoint = None

    # Hold pending snapshots open during poll() so only boundary drain() inspects them,
    # proving on_step never called blocking drain() AND history publication is gated!
    orig_finish = health_ledger.HealthLedger._finish_pending
    monkeypatch.setattr(
        health_ledger.HealthLedger, "_finish_pending",
        lambda self, *, wait: orig_finish(self, wait=True) if wait else None,
    )

    orig_read = health_ledger.read_status
    step_calls = [0]
    published = []

    def sick_rank1_on_step1(status, *, site, describe):
        if (step_calls[0] == 1 and site == "microphysics"
                and threading.current_thread().name.startswith("rank-1")):
            status[0] = 1
        return orig_read(status, site=site, describe=describe)

    monkeypatch.setattr(health_ledger, "read_status", sick_rank1_on_step1)

    def wrapped_stepper(st, c, **kw):
        step_calls[0] += 1
        return streamed(st, c, **kw)

    def on_hist(tree, node, ticks):
        if node.clock.step_count > 0:
            published.append(ticks)

    try:
        with pytest.raises(DeferredHealthError, match="RAINNC"):
            execute_experiment(
                model,
                steppers={1: wrapped_stepper},
                validate_state=False,
                history_handler=on_hist,
                pool_trim_per_period=False,
            )
        assert not published, f"sick state was published at {published}"
        # Both steps ran before history drain because on_step polled asynchronously!
        assert step_calls[0] == 2
    finally:
        run.close()

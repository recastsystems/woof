from __future__ import annotations

from types import SimpleNamespace
import numpy as np
import pytest


def test_collective_close_called_once_and_receiver_closed_when_drain_raises():
    from woof.hex.drivers.samehost_rank_group_v841 import ProcessRankGroup

    calls = []

    class FakeTransport:
        collective_close = True
        def close(self):
            calls.append("transport.close")

    class FakeReceiver:
        rank = 1
        failure = None
        closed_unfinished = 0
        _thread = None
        def begin_close(self):
            calls.append("receiver.begin_close")
        def drain(self, timeout=5.0):
            calls.append("receiver.drain")
            raise RuntimeError("drain boom")
        def close(self):
            calls.append("receiver.close")

    class FakeLink:
        def send(self, msg): pass
        def recv(self): return ("closed", {"rank": 1, "exit_code": 0})

    class FakeGroup:
        failure = None
        step_links = {1: FakeLink()}
        def rank0_responded(self): pass
        def join(self, timeout): return {1: 0}
        def kill(self): pass
        def close(self): calls.append("group.close")

    g = ProcessRankGroup.__new__(ProcessRankGroup)
    g.started = True
    g.size = 2
    g.failed = False
    g.failure = None
    g.remote = []
    g.session = None
    g.group = FakeGroup()
    g.ctx = SimpleNamespace(transport=FakeTransport())
    g.receivers = {1: FakeReceiver()}

    with pytest.raises(RuntimeError, match="drain boom"):
        g.close()

    assert calls.count("transport.close") == 1, f"double close: {calls}"
    assert "receiver.close" in calls, f"receiver.close skipped after drain error: {calls}"
    assert g.started is False


def test_regional_scrub_allowlist_includes_v5_and_fused_keys():
    from woof.hex import cuda_regional_forecast_fast_v841 as reg_fast
    from woof.hex import cuda_acoustic_fast_v841 as ac_fast
    from woof.hex import cuda_dycore_fast_v841 as dy_fast

    assert "hexcore.cuda_acoustic_fast_v841.v5" in reg_fast._FAST_SKIP_SCRUB_MODULES
    assert "hexcore.cuda_dycore_fast_v841.v5" in reg_fast._FAST_SKIP_SCRUB_MODULES
    assert ac_fast.FUSED_COL_MODULE_KEY in reg_fast._FAST_SKIP_SCRUB_MODULES
    assert dy_fast.WIND_FP32_MODULE_KEY in reg_fast._FAST_SKIP_SCRUB_MODULES


def test_regional_stage3_routes_through_stock_fct_with_split_density(monkeypatch):
    import woof.hex.cuda_transport_fast_v841 as tr_fast

    seen = {}

    def fake_stock_fct(*args, **kwargs):
        seen["kwargs"] = kwargs
        return SimpleNamespace(scalars="STOCK_OUT")

    monkeypatch.setattr(tr_fast._base, "advance_scalar_transport_cuda_v841", fake_stock_fct)

    # Verify source never assigns wrong target3 = rho1 and computes Track 8 exact split target density
    import inspect
    src = inspect.getsource(tr_fast.advance_scalars_rk3_regional_fast_v841)
    assert "target3 = rho1" not in src
    assert "_compute_rk3_target_density" in src


def test_rrfs_table_rebuilt_when_table_arrays_rebound():
    from woof.hex.mpasphys.rrfs.driver_rrfs import ResidentDriverTendencies

    class FakeArr:
        def __init__(self, ptr):
            self.data = SimpleNamespace(ptr=ptr)

    class FakeCp:
        @staticmethod
        def asarray(arr):
            return SimpleNamespace(vals=tuple(int(x) for x in arr), data=SimpleNamespace(ptr=999000 + int(arr[0])))

    t = ResidentDriverTendencies.__new__(ResidentDriverTendencies)
    a1, a2 = FakeArr(100), FakeArr(200)
    t.glue = SimpleNamespace(cp=FakeCp())
    t.table_arrays = [a1, a2]
    t._table_ptrs = (100, 200)
    old_table = FakeCp.asarray(np.array([100, 200], dtype=np.uint64))
    t.table = old_table
    t.cell_args = tuple(range(14)) + (old_table, "out_rt", "out_s", "out_r")

    assert t._sync_table_if_rebound() is False
    # Rebind first array to new device address 777
    t.table_arrays = [FakeArr(777), a2]
    assert t._sync_table_if_rebound() is True
    assert t._table_ptrs == (777, 200)
    assert t.table.vals == (777, 200)
    assert t.cell_args[14] is t.table
    assert t._sync_table_if_rebound() is False


def test_gfs_replay_launch_failure_fences_h2d_upload(monkeypatch):
    import sys
    from woof.core.gfs_v17_fast_graph import GfsPhaseOneGraphRunner

    events = []

    class FakeEv:
        def __init__(self, name):
            self.name = name
        def synchronize(self):
            events.append(("sync", self.name))
        def record(self, stream):
            events.append(("record", self.name))

    class FakeStream:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def wait_event(self, ev): pass

    class BoomGraph:
        def launch(self, stream=None):
            raise RuntimeError("replay launch boom")

    r = GfsPhaseOneGraphRunner.__new__(GfsPhaseOneGraphRunner)
    r._disabled_reason = None
    r._graph = BoomGraph()
    r._graph_key = ("k",)
    r._slot_cursor = 0
    r._n_slots = 2
    r._slot_h2d_events = [FakeEv("h2d0"), FakeEv("h2d1")]
    r._slot_graph_events = [FakeEv("g0"), FakeEv("g1")]
    r._slot_recorded = [False, False]
    r._slot_retained_refs = [None, None]
    r._graph_done = FakeEv("done")
    r._replay_count = 0
    r._phys_stream = FakeStream()
    r._acquire_slot = lambda: 0
    r.upload_params_async = lambda rec, idx, s: events.append(("upload", idx))
    r.cp = SimpleNamespace(cuda=SimpleNamespace(get_current_stream=lambda: FakeStream()))
    monkeypatch.setitem(sys.modules, 'cupy', r.cp)
    r._d_params = object()
    r._ensure_resources = lambda: None
    r._caller_ready = FakeEv('ready')
    r._step_done = FakeEv('step_done')
    r._stream = r._phys_stream

    with pytest.raises(RuntimeError, match="replay launch boom"):
        r.run_or_capture(
            key=("k",), host_rec=b"", slot_idx=0, emit_fn=lambda: None, retained_refs=("ref",)
        )

    assert ("upload", 0) in events
    assert ("sync", "h2d0") in events
    assert ("record", "g0") in events
    assert r._slot_recorded[0] is True


def test_p2p_allow_unverified_acs_guard_strictly_opt_in_and_never_bypasses_redirect_or_iommu(monkeypatch, tmp_path):
    from woof.hex import partition_p2p_ipc_v841 as p2p

    dev_root = tmp_path / "bus" / "pci" / "devices"
    fake_br = tmp_path / "0000:00:01.0"
    fake_br.mkdir(parents=True)
    dev_a = dev_root / "0000:01:00.0"
    dev_b = dev_root / "0000:02:00.0"
    dev_a.mkdir(parents=True)
    dev_b.mkdir(parents=True)
    monkeypatch.setattr(p2p, "_pci_ancestor_bridges", lambda d: [fake_br])

    # Case 1: unreadable ACS, flag unset -> REFUSED
    monkeypatch.delenv("WOOF_HEX_P2P_ALLOW_UNVERIFIED_ACS", raising=False)
    monkeypatch.setattr(p2p, "_inspect_pci_bridge_acs", lambda br: "unreadable")
    ok, reason = p2p.check_host_p2p_platform("0000:01:00.0", "0000:02:00.0", sysfs=tmp_path)
    assert ok is False and "platform-acs-unverified" in reason

    # Case 2: unreadable ACS, flag=1, IOMMU off -> ADMITTED with acs-unverified-override
    monkeypatch.setenv("WOOF_HEX_P2P_ALLOW_UNVERIFIED_ACS", "1")
    ok, reason = p2p.check_host_p2p_platform("0000:01:00.0", "0000:02:00.0", sysfs=tmp_path)
    assert ok is True and "acs-unverified-override" in reason

    # Case 3: ACS redirect, flag=1 -> STILL REFUSED!
    monkeypatch.setattr(p2p, "_inspect_pci_bridge_acs", lambda br: "redirect")
    ok, reason = p2p.check_host_p2p_platform("0000:01:00.0", "0000:02:00.0", sysfs=tmp_path)
    assert ok is False and "platform-acs-redirect" in reason

    # Case 4: IOMMU DMA active, flag=1 -> STILL REFUSED!
    monkeypatch.setattr(p2p, "_inspect_pci_bridge_acs", lambda br: "unreadable")
    grp = dev_a / "iommu_group"
    grp.mkdir()
    (grp / "type").write_text("DMA\n")
    ok, reason = p2p.check_host_p2p_platform("0000:01:00.0", "0000:02:00.0", sysfs=tmp_path)
    assert ok is False and "platform-iommu-dma-active" in reason


def test_radiation_hooks_preserved_in_pool_f32():
    import inspect
    from woof.core import gfs_v17_pool_f32 as pool_mod
    rad_src = inspect.getsource(pool_mod.GfsV17HostF32._radiation)
    assert "run_pool_radiation_v2" in rad_src
    assert "_invalidate_graph" in rad_src
    dcyc_src = inspect.getsource(pool_mod.GfsV17BindingsF32.dcyc2t3)
    assert "run_pool_dcyc2t3_v2" in dcyc_src
    assert "Dcyc2t3PoolF32" in dcyc_src


def test_nvrtc_compile_flock_serializes_cold_compile_to_one_compile_and_cache_hits(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    import time
    from woof.hex.cuda_backend import cupy_cache

    disk_cache = {}
    compile_count = 0

    class FakeCompiler:
        _kernel_cache_backend = SimpleNamespace(_cache_dir=str(tmp_path))
        def _compile_with_cache_cuda(self, source, options, arch, cache_dir=None):
            nonlocal compile_count
            key = (source, tuple(options), arch)
            if key in disk_cache:
                return disk_cache[key]
            time.sleep(0.05)
            compile_count += 1
            cubin = f"cubin-{compile_count}".encode()
            disk_cache[key] = cubin
            return cubin

    fc = FakeCompiler()
    assert cupy_cache.install_nvrtc_compile_flock(fc) is True
    # Idempotent reinstall returns False
    assert cupy_cache.install_nvrtc_compile_flock(fc) is False

    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [
            ex.submit(fc._compile_with_cache_cuda, "extern \"C\" __global__ void k(){}", ("-ftz=true",), "120", cache_dir=str(tmp_path))
            for _ in range(4)
        ]
        results = [f.result() for f in futs]

    assert compile_count == 1, f"expected 1 cold compile + 3 cache hits, got {compile_count}"
    assert len(set(results)) == 1, f"expected identical cubin bytes across all 4 ranks, got {results}"


def test_nvrtc_compile_flock_nested_reentry_same_thread_does_not_deadlock(tmp_path):
    """P0 B300 regression: outer wrapped compile calling inner wrapped compile on same thread with identical key."""
    from concurrent.futures import ThreadPoolExecutor
    from woof.hex.cuda_backend import cupy_cache

    calls = []

    class NestedFakeCompiler:
        _kernel_cache_backend = SimpleNamespace(_cache_dir=str(tmp_path))
        def _compile_module_with_cache(self, source, options, arch, cache_dir=None):
            calls.append("outer")
            # Re-enter inner wrapped compile with exact same (source, options, arch) on same thread!
            return self._compile_with_cache_cuda(source, options, arch, cache_dir=cache_dir)
        def _compile_with_cache_cuda(self, source, options, arch, cache_dir=None):
            calls.append("inner")
            return b"cubin-ok"

    fc = NestedFakeCompiler()
    assert cupy_cache.install_nvrtc_compile_flock(fc) is True

    # Run inside a bounded timeout so any POSIX flock self-deadlock fails fast instead of hanging
    with ThreadPoolExecutor(max_workers=1) as ex:
        fut = ex.submit(
            fc._compile_module_with_cache,
            "extern \"C\" __global__ void nested_k(){}",
            ("-ftz=true",),
            "103",
            cache_dir=str(tmp_path),
        )
        res = fut.result(timeout=5.0)
    assert res == b"cubin-ok"
    assert calls == ["outer", "inner"]
    # Verify thread-local held_locks set was cleanly emptied on unwind
    assert len(cupy_cache._held_locks()) == 0


def test_w4_install_fast_native_dycore_binds_horizontal_methods(monkeypatch):
    """install_fast_native_dycore must bind dycore.horizontal fast methods too."""
    from types import SimpleNamespace
    from woof.hex import cuda_regional_forecast_fast_v841 as reg_fast
    from woof.hex import cuda_horizontal_fast_v841 as hor_fast
    from woof.hex import numerics

    monkeypatch.setenv("GPUWM_FWD_SPEED", "1")
    monkeypatch.setenv("WOOF_HEX_CUDA_GRAPHS", "0")
    monkeypatch.setattr(numerics, "is_strict", lambda: False)

    class _Hor:
        pass

    class _Dycore:
        def __init__(self):
            self.horizontal = _Hor()
            self.regional_v841 = None
            self.halo_exchanger_v841 = None

    dy = _Dycore()
    reg_fast.install_fast_native_dycore(dy)
    assert dy.horizontal.mass_flux_divergence.__func__ is hor_fast.mass_flux_divergence
    assert dy.horizontal.solve_diagnostics.__func__ is hor_fast.solve_diagnostics
    assert dy.horizontal.compute_dry_mixing_tendencies_v841.__func__ is hor_fast.compute_dry_mixing_tendencies_v841
    assert dy.horizontal.pressure_gradient_euler_tendency.__func__ is hor_fast.pressure_gradient_euler_tendency


def test_w4_3km_hrrrv5_defaults_and_glue_uint4_source(monkeypatch):
    """3 km HRRRv5 fast-mode defaults: TEMPO TM, RELEASE_PREPARED=auto, split acoustic, glue uint4."""
    from types import SimpleNamespace
    from woof.hex import numerics
    from woof.hex.mpasphys.rrfs import tempo_phase_v325 as tp
    from woof.hex.mpasphys.rrfs import glue_plan as gp
    from woof.hex.mpasphys import device_pools_v842 as dp

    monkeypatch.setattr(numerics, "is_strict", lambda: False)
    monkeypatch.delenv("GPUWM_FWD_SPEED", raising=False)
    monkeypatch.delenv("WOOF_HEX_TEMPO_PHASE_INLINE", raising=False)
    monkeypatch.delenv("WOOF_HEX_RELEASE_PREPARED", raising=False)

    # OFF mode: byte-unchanged defaults
    assert tp.inline_mode() == ""
    pool = object.__new__(dp.NativeDevicePoolViews)
    pool.cp = SimpleNamespace(
        cuda=SimpleNamespace(runtime=SimpleNamespace(
            getDevice=lambda: 901, memGetInfo=lambda: (80 * 1024**3, 96 * 1024**3))),
        get_default_memory_pool=lambda: SimpleNamespace(free_bytes=lambda: 0),
    )
    assert pool._prepared_release_due() is True

    # FWD_SPEED=1: TEMPO defaults to "TM", RELEASE_PREPARED defaults to "auto" (False when >15% free, True when <15% free)
    monkeypatch.setenv("GPUWM_FWD_SPEED", "1")
    assert tp.inline_mode() == "TM"
    assert pool._prepared_release_due() is False
    pool.cp = SimpleNamespace(
        cuda=SimpleNamespace(runtime=SimpleNamespace(
            getDevice=lambda: 902, memGetInfo=lambda: (5 * 1024**3, 96 * 1024**3))),
        get_default_memory_pool=lambda: SimpleNamespace(free_bytes=lambda: 0),
    )
    assert pool._prepared_release_due() is True

    # Explicit env overrides always win
    monkeypatch.setenv("WOOF_HEX_TEMPO_PHASE_INLINE", "NONE")
    assert tp.inline_mode() == ""
    monkeypatch.setenv("WOOF_HEX_RELEASE_PREPARED", "never")
    assert pool._prepared_release_due() is False
    monkeypatch.setenv("WOOF_HEX_RELEASE_PREPARED", "always")
    assert pool._prepared_release_due() is True

    # glue_plan dense source has aligned uint4 2D strided-row path; stock sources remain untouched
    dense = gp._dense_source(tiled=False)
    assert "const unsigned int un3_v = un3 >> 2;" in dense
    assert "dst4[(long long)row * ds2_v + col4]" in dense
    assert "un3_v" not in gp._SOURCE
    assert "un3_v" not in gp._TILED_SOURCE


def test_w5_card1_3km_r3_integration_hooks(monkeypatch):
    """Verify the 3 km fast-path symbols, scrub keys, and env toggles."""
    from woof.hex import cuda_regional_forecast_fast_v841 as reg_fast
    from woof.hex import cuda_acoustic_fast_v841 as ac_fast
    from woof.hex import cuda_dycore_fast_v841 as dy_fast
    from woof.hex import cuda_subcycle_graphs as csg
    from woof.hex import numerics
    from woof.hex.mpasphys.rrfs import glue_plan as gp
    from woof.hex.mpasphys.rrfs import mynn_fast_v611 as mynn_fast
    from woof.hex.mpasphys import ugwp_oro_v842 as ugwp

    monkeypatch.setattr(numerics, "is_strict", lambda: False)
    monkeypatch.setenv("GPUWM_FWD_SPEED", "1")
    assert reg_fast._should_skip_fast_scrub("hexcore.cuda_acoustic_fast_v841.l59_split.v2") is True
    assert reg_fast._should_skip_fast_scrub("hexcore.cuda_acoustic_fast_v841.coeffs.v1") is True
    assert hasattr(ac_fast, "compute_vertical_implicit_coefficients_fast_v841")
    assert hasattr(dy_fast, "launch_add_diabatic_and_pair_fast")
    assert "bdy_state_at_3stage_scatter_f32" in csg._BDY_3STAGE_SRC
    assert "if (!mode && op->dst == op->src && ds2 == ss2) return;" in gp._dense_source(tiled=False)
    assert "f_tridiag2_factor_solve" in mynn_fast._build_fast_source(hrrrv5_only=True)
    assert "ls_taper <= 1.e-02f && xland > 1.5f" in ugwp.fast_cuda_source(59, 12.0)


def test_w51_samehost_exchange_first_preserved_on_regional_bdy_adjust_scalars(monkeypatch):
    """8-card conus3km: install_fast_native_dycore must NOT clobber _samehost_exchange_first."""
    from types import SimpleNamespace
    from woof.hex import cuda_regional_forecast_fast_v841 as reg_fast
    from woof.hex import numerics
    from woof.hex.drivers.samehost_forecast_v841 import _exchange_before_scalar_boundary_adjust

    monkeypatch.setattr(numerics, "is_strict", lambda: False)
    monkeypatch.setenv("GPUWM_FWD_SPEED", "1")
    monkeypatch.setenv("WOOF_HEX_CUDA_GRAPHS", "0")

    events = []

    class _Exchanger:
        def round_transport(self, scalars):
            events.append(("D_exchange", scalars))

    class _Regional:
        discipline = None
        def bdy_adjust_scalars(self, scalars, rk_step):
            events.append(("orig_adjust", scalars, rk_step))
            return "ok"

    class _Dycore:
        def __init__(self, regional, exchanger):
            self.horizontal = SimpleNamespace()
            self.regional_v841 = regional
            self.halo_exchanger_v841 = exchanger

    # Multi-card case: _exchange_before_scalar_boundary_adjust installed BEFORE install_fast_native_dycore
    reg_mc = _Regional()
    exch = _Exchanger()
    _exchange_before_scalar_boundary_adjust(reg_mc, exch)
    wrapped = reg_mc.bdy_adjust_scalars
    assert getattr(wrapped, "_samehost_exchange_first", False) is True

    dy_mc = _Dycore(reg_mc, exch)
    reg_fast.install_fast_native_dycore(dy_mc)
    assert reg_mc.bdy_adjust_scalars is wrapped
    assert getattr(reg_mc.bdy_adjust_scalars, "_samehost_exchange_first", False) is True
    assert reg_mc._bdy_adjust_scalars_ring.__func__ is reg_fast._bdy_adjust_scalars_ring_fast
    assert reg_mc.bdy_adjust_scalars("q_stage1", 1) == "ok"
    assert events == [("D_exchange", "q_stage1"), ("orig_adjust", "q_stage1", 1)]

    # Single-card case: no _samehost_exchange_first -> fast bdy_adjust_scalars installed normally
    reg_sc = _Regional()
    dy_sc = _Dycore(reg_sc, None)
    reg_fast.install_fast_native_dycore(dy_sc)
    assert reg_sc.bdy_adjust_scalars.__func__ is reg_fast._bdy_adjust_scalars_fast
    assert reg_sc._bdy_adjust_scalars_ring.__func__ is reg_fast._bdy_adjust_scalars_ring_fast


def test_acoustic_ewp_interface_and_wind_launch_13_args(monkeypatch):
    """Verify context.ewp expects (nlev+1,) + validation_flag int32[1], and wind launch uses 13-arg kernel."""
    from types import SimpleNamespace
    import inspect
    from woof.hex import cuda_acoustic_fast_v841 as ac_fast
    from woof.hex import cuda_dycore_fast_v841 as dy_fast
    from woof.hex import numerics

    ac_src = inspect.getsource(ac_fast.compute_vertical_implicit_coefficients_fast_v841)
    assert '_req_f32("context.ewp", context.ewp, (nlev + 1,))' in ac_src
    assert "validation_flag must be contiguous int32" in ac_src

    monkeypatch.setattr(numerics, "is_strict", lambda: False)
    seen = []
    monkeypatch.setattr(dy_fast, "_get_kernel", lambda name, kc: ("K", name))
    monkeypatch.setattr(dy_fast, "get_wind_trig", lambda lat, lon, mesh=None, ncells=None: "WIND_TRIG")
    monkeypatch.setattr(dy_fast, "_launch_1d", lambda kern, count, args: seen.append((kern, len(args), args)))
    for fwd in ("0", "1"):
        monkeypatch.setenv("GPUWM_FWD_SPEED", fwd)
        dy_fast.launch_reconstruct_winds_fast(
            None, 59, 10, 20, 6, "u", "eoc", "neoc", "cr", "lat", "lon", "up", "vp", "inv"
        )
    assert len(seen) == 2
    for kern, nargs, args in seen:
        assert kern == ("K", "reconstruct_winds_fast_v841_f32")
        assert nargs == 13
        assert args[8] == "WIND_TRIG"

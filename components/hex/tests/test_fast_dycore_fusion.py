"""Track 8 Round-2 fast-dycore & CUDA-Graph acoustic unit tests (CPU-safe)."""
from __future__ import annotations

import ctypes
import re
import threading
from types import SimpleNamespace
import numpy as np
import pytest

from woof.hex import numerics
from woof.hex import cuda_acoustic_fast_v841 as ac_fast
from woof.hex import cuda_dycore_fast_v841 as dyc_fast
from woof.hex import cuda_horizontal_fast_v841 as horiz_fast
from woof.hex import cuda_regional_forecast_fast_v841 as reg_fast
from woof.hex import cuda_transport_fast_v841 as tr_fast
from woof.hex.cuda_backend.regional_admission import (
    MINTED_KERNEL_SET_SHA256,
    kernel_set_sha256,
)


def test_regional_kernel_set_digest_untouched():
    """All 18 REGIONAL_KERNEL_SOURCES must match the exact 64-hex minted digest."""
    actual = kernel_set_sha256()
    assert actual == MINTED_KERNEL_SET_SHA256, (
        f"REGIONAL_KERNEL_SOURCES digest drifted: {actual} != {MINTED_KERNEL_SET_SHA256}"
    )


def test_regional_scrub_skip_audited_allowlist_and_respects_flags(monkeypatch):
    monkeypatch.setattr(numerics, "is_strict", lambda: False)
    monkeypatch.delenv("GPUWM_FWD_SPEED", raising=False)
    monkeypatch.delenv("WOOF_HEX_FAST_DYCORE", raising=False)
    audited = (
        "hexcore.cuda_acoustic_fast_v841.v6",
        "hexcore.cuda_dycore_fast_v841.v6",
        "hexcore.cuda_transport_fast_v841.hyb8.rk12.nt10",
        "hexcore.cuda_transport_fast_v841.hyb8.fct.nt10",
        "hexcore.cuda_transport_fast_v841.hyb8.fct_split.nt5",
        "hexcore.cuda_transport_fast_v841.target.v1",
    )
    for key in audited:
        assert reg_fast._should_skip_fast_scrub(key) is False

    # Master=1 with explicit fast_dycore=0 must NOT grant the exemption!
    monkeypatch.setenv("GPUWM_FWD_SPEED", "1")
    monkeypatch.setenv("WOOF_HEX_FAST_DYCORE", "0")
    for key in audited:
        assert reg_fast._should_skip_fast_scrub(key) is False

    # Master=1 with fast_dycore enabled -> audited allowlist admitted, unknown versions refused
    monkeypatch.delenv("WOOF_HEX_FAST_DYCORE", raising=False)
    for key in audited:
        assert reg_fast._should_skip_fast_scrub(key) is True
    for refused in (
        "hexcore.cuda_dynamics_v841",
        "woof.hex.cuda_acoustic_fast_v841.v999",
        "hexcore.cuda_transport_fast_v841.hyb8.fct.nt99",
        "woof.hex.cuda_dycore_fast_v841.experimental",
    ):
        assert reg_fast._should_skip_fast_scrub(refused) is False

    # Installed _fast_scrub hook reports dynamic _will_skip_acoustic_fast()
    calls = []

    class _Disc:
        def scrub(self, name, args, *, module_key=None):
            calls.append((name, module_key))

    disc = _Disc()
    cache = SimpleNamespace(post_launch=disc.scrub)
    reg = SimpleNamespace(discipline=disc, kernels=SimpleNamespace(_cache=cache))
    dycore = SimpleNamespace(regional_v841=reg, cache=cache)
    reg_fast.install_fast_regional_methods(dycore)
    assert cache.post_launch._will_skip_acoustic_fast() is True
    cache.post_launch("k", (), module_key="hexcore.cuda_acoustic_fast_v841.v6")
    assert calls == []
    # P1-3: rho_edge_fast_v841 must NOT skip regional scrub (padded edge needs 0.0 pool value)
    cache.post_launch("rho_edge_fast_v841", (), module_key="hexcore.cuda_dycore_fast_v841.v6")
    assert calls == [("rho_edge_fast_v841", "hexcore.cuda_dycore_fast_v841.v6")]
    # The recovered theta_m: the garbage cell is 1.0/1.0, its pool value 0.0, and the edges of the two specified-zone
    # rows read it (native theta_m(nCells+1); rthdynten of zones 6 and 7 was 2e-3 K/s off).
    calls.clear()
    cache.post_launch("recover_cells_fast_v841", (), module_key="hexcore.cuda_dycore_fast_v841.v6")
    assert calls == [("recover_cells_fast_v841", "hexcore.cuda_dycore_fast_v841.v6")]
    calls[:] = [("rho_edge_fast_v841", "hexcore.cuda_dycore_fast_v841.v6")]
    cache.post_launch("k", (), module_key="hexcore.cuda_dynamics_v841")
    assert calls == [
        ("rho_edge_fast_v841", "hexcore.cuda_dycore_fast_v841.v6"),
        ("k", "hexcore.cuda_dynamics_v841"),
    ]
    monkeypatch.setenv("WOOF_HEX_FAST_DYCORE", "0")
    assert cache.post_launch._will_skip_acoustic_fast() is False


def test_acoustic_graph_abi_ring_capacity_ptds_keys_and_gates(monkeypatch):
    monkeypatch.setattr(numerics, "is_strict", lambda: False)
    assert ctypes.sizeof(ac_fast._AcousticGraphArgs) == 376
    assert "static_assert(sizeof(AcousticGraphArgs) == 376" in ac_fast._FAST_ACOUSTIC_SOURCE
    # 15 km four-card fix: ring slots >= 256 to eliminate mid-step wraparound sync
    assert ac_fast._GRAPH_RING_SLOTS >= 256

    # P0-2: per-thread default streams (ptr in 0, 1, 2) must yield distinct keys across threads that are alive at
    # the same time.  Both threads wait for each other after taking their key: a thread that has ended may hand its
    # identity to the next one (CPython reuses it), and a ring keyed to a thread that has ended is not shared.
    keys = []
    both_alive = threading.Barrier(2)

    def _probe():
        keys.append(ac_fast._stream_owner_key(0, 2))
        both_alive.wait(timeout=5)

    t1, t2 = threading.Thread(target=_probe), threading.Thread(target=_probe)
    t1.start(); t2.start(); t1.join(timeout=5); t2.join(timeout=5)
    assert len(keys) == 2 and keys[0] != keys[1]
    # Explicit stream ptrs share owner key (serialized via ring.lock)
    assert ac_fast._stream_owner_key(0, 0x123456)[2] == 0

    class _FakeStream:
        def __init__(self, capturing=False):
            self._cap = capturing
        def is_capturing(self):
            return self._cap

    def _fake_cp(capturing=False):
        return SimpleNamespace(
            cuda=SimpleNamespace(
                get_current_stream=lambda: _FakeStream(capturing),
                runtime=SimpleNamespace(streamCaptureModeThreadLocal=1),
                alloc_pinned_memory=lambda n: None,
            )
        )

    monkeypatch.delenv("WOOF_HEX_ACOUSTIC_GRAPH", raising=False)
    monkeypatch.delenv("WOOF_HEX_CUDA_GRAPHS", raising=False)
    monkeypatch.setenv("GPUWM_FWD_SPEED", "1")
    monkeypatch.delenv("WOOF_HEX_FAST_DYCORE", raising=False)

    assert ac_fast._acoustic_graph_enabled(_fake_cp(False), SimpleNamespace(post_launch=None)) is True
    assert ac_fast._acoustic_graph_enabled(_fake_cp(True), SimpleNamespace(post_launch=None)) is False
    assert ac_fast._acoustic_graph_enabled(_fake_cp(False), SimpleNamespace(post_launch=lambda *a, **k: None)) is False

    fast_hook = lambda *a, **k: None
    fast_hook._skips_fast_modules = True
    fast_hook._will_skip_acoustic_fast = lambda: reg_fast._should_skip_fast_scrub("hexcore.cuda_acoustic_fast_v841.v6")
    assert ac_fast._acoustic_graph_enabled(_fake_cp(False), SimpleNamespace(post_launch=fast_hook)) is True
    monkeypatch.setenv("WOOF_HEX_FAST_DYCORE", "0")
    assert ac_fast._acoustic_graph_enabled(_fake_cp(False), SimpleNamespace(post_launch=fast_hook)) is False

    monkeypatch.delenv("WOOF_HEX_FAST_DYCORE", raising=False)
    monkeypatch.setenv("WOOF_HEX_ACOUSTIC_GRAPH", "0")
    assert ac_fast._acoustic_graph_enabled(_fake_cp(False), SimpleNamespace(post_launch=None)) is False
    monkeypatch.delenv("WOOF_HEX_ACOUSTIC_GRAPH", raising=False)
    monkeypatch.setenv("WOOF_HEX_CUDA_GRAPHS", "0")
    assert ac_fast._acoustic_graph_enabled(_fake_cp(False), SimpleNamespace(post_launch=None)) is False


def test_two_rank_timeout_bounded_round_c_and_eviction():
    """Timeout-bounded two-rank concurrency check for ring retirement & barrier exchange order."""
    # Simulate two ranks exchanging via a strict 2-party barrier (StepSlot/ProcessHalo contract)
    # while concurrently exercising ring acquire/upload/replay/retire and cache clears.
    barrier = threading.Barrier(2, timeout=5.0)
    log: dict[int, list[tuple[str, int]]] = {0: [], 1: []}
    errors: list[BaseException] = []

    class _FakeEvent:
        def __init__(self):
            self.done = False
            self.synced = 0
        def record(self, stream):
            self.done = False
        def synchronize(self):
            self.synced += 1
            self.done = True

    class _FakeMem:
        def __init__(self, n):
            self._buf = (ctypes.c_ubyte * n)()
            self.ptr = ctypes.addressof(self._buf)

    class _FakeDevCtx:
        def __init__(self, dev): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False

    class _FakeCp:
        uint8 = np.uint8
        def __init__(self):
            self.cuda = SimpleNamespace(
                Device=_FakeDevCtx,
                Event=lambda disable_timing=True: _FakeEvent(),
                alloc_pinned_memory=lambda n: _FakeMem(n),
                runtime=SimpleNamespace(
                    memcpyHostToDevice=1,
                    memcpyAsync=lambda dst, src, n, kind, stream: None,
                ),
            )
        def empty(self, shape, dtype=np.uint8):
            buf = (ctypes.c_ubyte * int(shape[0]))()
            return SimpleNamespace(data=SimpleNamespace(ptr=ctypes.addressof(buf)), _buf=buf)

    fake_cp = _FakeCp()
    fake_stream = SimpleNamespace(ptr=2)  # PTDS sentinel across both threads!
    ac_fast.clear_acoustic_graph_cache()

    def _rank_worker(rank: int) -> None:
        try:
            for step in range(1, 7):
                ring = ac_fast._get_arg_ring(fake_cp, 0, fake_stream.ptr)
                with ring.lock:
                    if not ring.retired:
                        slot, h_mem, ev = ring.next_host_slot()
                        ring.upload(slot, h_mem, ev, fake_stream)
                        ring.record_replay_done(fake_stream)
                log[rank].append(("compute", step))
                # Round C barrier: both ranks must arrive in exact lockstep (deadlock -> BrokenBarrierError)
                barrier.wait()
                log[rank].append(("round_c", step))
                barrier.wait()
                if step == 3 and rank == 0:
                    ac_fast.clear_acoustic_graph_cache()
                barrier.wait()
        except BaseException as exc:
            errors.append(exc)

    t0 = threading.Thread(target=_rank_worker, args=(0,))
    t1 = threading.Thread(target=_rank_worker, args=(1,))
    t0.start(); t1.start()
    t0.join(timeout=10.0); t1.join(timeout=10.0)
    assert not t0.is_alive() and not t1.is_alive(), "Two-rank barrier worker timed out!"
    assert errors == [], f"Two-rank worker errors: {errors}"
    assert log[0] == log[1]
    assert len(log[0]) == 12
    ac_fast.clear_acoustic_graph_cache()


def test_transport_cuda_source_fixes_split_tus_and_vram_ordering():
    src = tr_fast._FAST_TRANSPORT_SOURCE
    # 1. Rank-0 compile fix: n_cells_solve must NOT appear in fct_finish_hvlimit_split_hybrid_v841
    split_body = tr_fast._FAST_TRANSPORT_FCT_SPLIT_SOURCE.split("fct_finish_hvlimit_split_hybrid_v841")[1]
    assert "n_cells_solve" not in split_body
    # 2. Rank-0 regional FCT residual fix: masks 4 or 5 only (not > 0)
    assert "(bme == 4 || bme == 5)" in src
    assert "bdy_mask_edge[edge] > 0" not in src
    # 3. Focused split TUs exist (multi-card split FCT does not compile single-card FCT kernels)
    assert "fct_vh_low_order_scale_split_hybrid_v841" in tr_fast._FAST_TRANSPORT_FCT_SPLIT_SOURCE
    assert "fct_vh_low_order_scale_hybrid_v841" not in tr_fast._FAST_TRANSPORT_FCT_SPLIT_SOURCE
    assert "fct_vh_low_order_scale_hybrid_v841" in tr_fast._FAST_TRANSPORT_FCT_SOURCE
    assert "transport_standard_finish_hybrid_v841" in tr_fast._FAST_TRANSPORT_RK12_SOURCE
    assert "check_scalars_finite_v841" in tr_fast._TARGET_DENSITY_SOURCE
    # 4. Multi-card s12_chunk is rank-uniform (no bytes_per_tracer_s12 / rank-local ncells+nedges)
    py_src = open(tr_fast.__file__, encoding="utf-8").read()
    assert "bytes_per_tracer_s12" not in py_src
    # 5. Single-card global & regional transport scratch is bounded: the tracer chunks follow the scratch budget
    #    (WOOF_HEX_FAST_TRANSPORT_BUDGET_MB, 1536 MiB unless set), so the live FCT buffers never scale with the
    #    tracer count, and a chunk is never more than one budget's worth of tracers.
    plan = tr_fast._budget_chunk_plan(40, 59, 51_660, 155_000)
    per_tracer = ((6 * 59 + 1) * 51_660 + 2 * 59 * 155_000) * 4
    assert sum(nt for _, nt in plan) == 40
    assert max(nt for _, nt in plan) * per_tracer <= (1536 << 20)
    assert "_budget_chunk_plan(ntracers, nlev, ncells, nedges)" in py_src
    # 6. Carrier validator rejects wrong dtype / non-contiguous arrays
    good = np.zeros((2, 4, 5), dtype=np.float32)
    tr_fast._validate_transport_carriers(good, good)
    with pytest.raises(ValueError):
        tr_fast._validate_transport_carriers(good, np.zeros((2, 4, 5), dtype=np.float64))
    with pytest.raises(ValueError):
        tr_fast._validate_transport_carriers(np.asfortranarray(good), None)


def test_horizontal_fast_no_missing_vertex_symbol_and_no_fp64_trig_in_dycore():
    h_src = open(horiz_fast.__file__, encoding="utf-8").read()
    assert "launch_vertex_diagnostics_fast" not in h_src

    # Verify reconstruct_winds_fast_v841_f32 uses precomputed wind_trig (no runtime cosf/sinf)
    rw_body = dyc_fast._FAST_DYCORE_SOURCE.split("reconstruct_winds_fast_v841_f32")[1]
    assert "wind_trig" in rw_body
    assert "cosf(" not in rw_body and "sinf(" not in rw_body

    # Verify zero explicit double types in our own fast kernel bodies (excluding shared CUDA_FTZ_HELPERS)
    from woof.hex.cuda_fp32 import CUDA_FTZ_HELPERS
    for name, src in (
        ("acoustic", ac_fast._FAST_ACOUSTIC_SOURCE[len(CUDA_FTZ_HELPERS):]),
        ("dycore", dyc_fast._FAST_DYCORE_SOURCE[len(CUDA_FTZ_HELPERS):]),
        ("transport_rk12", tr_fast._FAST_TRANSPORT_RK12_SOURCE),
        ("transport_fct", tr_fast._FAST_TRANSPORT_FCT_SOURCE),
        ("transport_fct_split", tr_fast._FAST_TRANSPORT_FCT_SPLIT_SOURCE),
        ("target", tr_fast._TARGET_DENSITY_SOURCE),
    ):
        no_comments = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
        no_comments = re.sub(r"//.*", "", no_comments)
        assert re.search(r"\bdouble\b", no_comments) is None, f"Found explicit double in {name}"


def test_the_passes_before_a_subcycle_capture_launch_what_the_capture_will(monkeypatch):
    """An inner acoustic graph there leaves the captured kernels to be loaded inside the capture, which refuses it."""
    from types import SimpleNamespace as NS
    from woof.hex import cuda_acoustic_fast_v841 as fast
    from woof.hex.cuda_subcycle_graphs import graph_launch_scope
    for name in ("WOOF_HEX_ACOUSTIC_GRAPH", "WOOF_HEX_CUDA_GRAPHS"):
        monkeypatch.delenv(name, raising=False)
    cp = NS(cuda=NS(get_current_stream=lambda: NS(is_capturing=lambda: False), alloc_pinned_memory=None,
                    runtime=NS(streamCaptureModeThreadLocal=1)))
    cache = NS(post_launch=None)
    assert fast._acoustic_graph_enabled(cp, cache)
    with graph_launch_scope():
        assert not fast._acoustic_graph_enabled(cp, cache)
    assert fast._acoustic_graph_enabled(cp, cache)

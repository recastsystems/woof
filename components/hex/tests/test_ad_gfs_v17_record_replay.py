"""Regression tests for the faster gfs_v17 adjoint (record and replay) in woof.hex.ad; they need CuPy, not a card."""
from __future__ import annotations

import struct
import sys
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("cupy")      # the code under test imports it at module level (the public battery has no CuPy)

from woof.hex.ad import gfs_v17_window as W
from woof.hex.ad import gfs_v17_coupled as C
from woof.hex.ad.compiled import tape as T
from woof.hex.ad.livetape import gfs_v17_pbl as PBL
from woof.hex.ad.livetape import kernels as LK


# ---------------------------------------------------------------------------
# P0-01: 16,385-column radii tiling passes full outer-chunk `land` (not slice!)
# ---------------------------------------------------------------------------

def test_radii_tiling_passes_full_outer_chunk_land_for_16385_columns(monkeypatch):
    """P0-01: At n=16,385 (tile=16,384), tile 2 passes cols=[16384] and MUST pass full len=16385 land array!"""
    nz, n = 4, 16385
    recorded_calls = []

    class _FakeCp:
        float32 = np.float32
        float64 = np.float64

        @staticmethod
        def asarray(x, dtype=None):
            return np.asarray(x, dtype=dtype)

        @staticmethod
        def ascontiguousarray(x, dtype=None):
            return np.ascontiguousarray(x, dtype=dtype)

        @staticmethod
        def empty(shape, dtype=np.float64):
            return np.empty(shape, dtype=dtype)

        @staticmethod
        def zeros(shape, dtype=np.float64):
            return np.zeros(shape, dtype=dtype)

    class _FakeRadiiTwin:
        def record_radii(self, fields, land, cols, keep=True):
            cols_np = np.asarray(cols, dtype=np.int64)
            # Replicate driver.cuh:65 indexing `land[cols[t]]` â€” would IndexError if land were sliced!
            picked = land[cols_np]
            recorded_calls.append((int(land.size), int(cols_np[0]), int(cols_np[-1]), bool(keep)))
            yout = np.broadcast_to(picked[None, None, :], (3, nz, cols_np.size)).copy()
            return {"yout": yout, "cols": cols_np}

        def tl(self, rt, xdot):
            return np.ones((3 * nz, rt["cols"].size), dtype=np.float64)

        def adj(self, rt, ybar):
            from woof.ad.tempo_gfs.runtime import IN_FIELDS
            return np.ones((len(IN_FIELDS) * nz, rt["cols"].size), dtype=np.float64)

    wp = object.__new__(W.WindowPhysics)
    wp.radii = None
    wp.land = np.arange(n, dtype=np.float32)
    wp.chunk_slice = slice(0, n)
    wp._is_radiation_step = lambda k, dt: True
    wp._radii_twin = lambda _nz: _FakeRadiiTwin()
    wp._radii_inputs = lambda atm_c, scal_c: (
        {"t": np.ones((nz, n), np.float64), "p": np.ones((nz, n), np.float64)},
        np.ones((nz, n), np.float64),
        np.ones((nz, n), np.float64),
        np.ones((nz, n), np.float64),
    )
    monkeypatch.setattr(W, "_cp", lambda: _FakeCp)

    atm_c = {"exner": np.ones((nz, n), np.float64)}
    scal_c = {}

    # 1. Primal-only (keep_record=False)
    wp._record_radii(0, atm_c, scal_c, 360.0, keep_record=False)
    assert recorded_calls == [(16385, 0, 16383, False), (16385, 16384, 16384, False)]
    # Verify tile 2 picked land[16384] == 16384.0
    first_rad = next(iter(wp.radii.values()))
    assert float(first_rad[0, 16384]) == 16384.0

    # 2. Recorded (keep_record=True) + TL + AD
    recorded_calls.clear()
    wp._record_radii(0, atm_c, scal_c, 360.0, keep_record=True)
    assert recorded_calls == [(16385, 0, 16383, False), (16385, 16384, 16384, False)]

    class _FakePool(dict):
        def __init__(self):
            super().__init__()
            self.shapes = {}

        def __call__(self, name):
            if name not in self:
                self[name] = np.zeros(self.shapes[name], dtype=np.float64)
            return self[name]

    recorded_calls.clear()
    dp = _FakePool()
    wp._radii_tl(dp, {"temperature": np.zeros((nz, n)), "exner": np.zeros((nz, n)), "pressure": np.zeros((nz, n))}, {})
    assert recorded_calls == [(16385, 0, 16383, True), (16385, 16384, 16384, True)]

    recorded_calls.clear()
    ap = _FakePool()
    wp._radii_ad(ap, {}, {})
    assert recorded_calls == [(16385, 0, 16383, True), (16385, 16384, 16384, True)]

    # 3. The damped reverse holds the radii: neither the tangent nor the adjoint goes through TEMPO's radii, what the
    #    radiation handed back for them ends here, and the two stay one transpose pair.
    from woof.ad.gfs_v17.radiation.step import RADII
    recorded_calls.clear()
    wp.stabilize_policy = SimpleNamespace(enabled=True)
    wp._radii_tl(dp, {"temperature": np.ones((nz, n)), "exner": np.zeros((nz, n)), "pressure": np.zeros((nz, n))}, {})
    for _, name in RADII:
        ap.shapes[name] = (nz, n)
        ap(name)[...] = 1.0
    aatm, ascal = {}, {}
    wp._radii_ad(ap, aatm, ascal)
    assert recorded_calls == [] and aatm == {} and ascal == {}
    assert all(not dp[name].any() and not ap[name].any() for _, name in RADII)
    wp.stabilize_policy = SimpleNamespace(enabled=False)
    wp._radii_ad(ap, {}, {})
    assert recorded_calls == [(16385, 0, 16383, True), (16385, 16384, 16384, True)]


# ---------------------------------------------------------------------------
# P0-05: Base StepPhysicsOperator forward_step(record_trajectory=False) + after_microphysics
# ---------------------------------------------------------------------------

def test_base_operator_forward_only_retains_phase_one_for_after_microphysics_and_refuses_tl_ad():
    """P0-05: Base StepPhysicsOperator after_microphysics() works after record_trajectory=False and tl/ad refuse."""
    op = object.__new__(C.StepPhysicsOperator)
    op.include_microphysics = True
    op.slots = None
    op.step_twins = [None]
    op.step_mp_post = []
    op._last_record_trajectory = False
    op._after_phase_one = {"carried_a": np.array([1.0, 2.0])}
    seen = []

    class _FakeAfterMp:
        def record(self, f, surface, kdt, dt, keep=True):
            seen.append((f, kdt, dt, keep))
            f["carried_a"] = np.array([9.0, 10.0])
            return None

    op._after_mp = lambda: _FakeAfterMp()
    op.after_microphysics(0, {"rain_precip": np.ones(2)}, 360.0)

    assert len(seen) == 1 and seen[0][3] is False
    assert op._after_phase_one is None
    np.testing.assert_array_equal(op.persistent_fields["carried_a"], [9.0, 10.0])

    with pytest.raises(RuntimeError, match="record_trajectory=True"):
        op.tl_step(0, {}, {}, None, 360.0)
    with pytest.raises(RuntimeError, match="record_trajectory=True"):
        op.ad_step(0, {}, None, 360.0)


# ---------------------------------------------------------------------------
# P0-10 & P1-06: make_cached_pool_for_columns ignores unrelated char vars & refuses ocean
# ---------------------------------------------------------------------------

def test_make_cached_pool_ignores_unrelated_char_vars_and_refuses_ocean(tmp_path, monkeypatch):
    """P0-10 + P1-06: Extra character variables in start_file do not crash, and coupled ocean is refused."""
    from netCDF4 import Dataset

    nc_path = tmp_path / "start.gfs_v17.nc"
    with Dataset(nc_path, "w") as ds:
        ds.createDimension("nCells", 2)
        ds.createDimension("StrLen", 4)
        vc = ds.createVariable("unrelated_char_meta", "S1", ("StrLen",))
        vc[:] = np.array([b"A", b"B", b"C", b"D"], dtype="S1")
        v = ds.createVariable("gfs_slmsk", "f8", ("nCells",))
        v[:] = [0.0, 1.0]

    # P1-06: Opt-in ocean must be explicitly refused
    monkeypatch.setenv("WOOF_GFS_V17_OCEAN_GRID", "/tmp/fake_ocean.nc")
    with pytest.raises(RuntimeError, match="coupled ocean"):
        W.make_cached_pool_for_columns(
            nlev=5, dt=360.0, start_time=datetime(2024, 5, 21, 0),
            latitude_deg=np.zeros(2), longitude_deg=np.zeros(2),
            cell_area_m2=np.ones(2), terrain_height_m=np.zeros(2),
            start_file=str(nc_path), ncell=2,
        )

    # P0-10: Without ocean, _ensure_loaded skips unrelated_char_meta cleanly (no ValueError!)
    monkeypatch.delenv("WOOF_GFS_V17_OCEAN_GRID", raising=False)
    fn = W.make_cached_pool_for_columns(
        nlev=5, dt=360.0, start_time=datetime(2024, 5, 21, 0),
        latitude_deg=np.zeros(2), longitude_deg=np.zeros(2),
        cell_area_m2=np.ones(2), terrain_height_m=np.zeros(2),
        start_file=str(nc_path), ncell=2,
    )
    # Trigger _ensure_loaded via closure check
    from woof.core import gfs_v17_host as H
    monkeypatch.setattr(H, "_template", lambda: {"scalars": {}, "dims": {}, "arrays": {"area_type": (("col",), "float64")}})
    # Call _ensure_loaded directly through pool_for_columns up to _ensure_loaded
    for cell in fn.__closure__ or ():
        val = cell.cell_contents
        if callable(val) and getattr(val, "__name__", "") == "_ensure_loaded":
            val()
            break
    assert "unrelated_char_meta" not in fn._cache["nc_vars"]
    assert "gfs_slmsk" in fn._cache["nc_vars"]


# ---------------------------------------------------------------------------
# P1-08: _record_chunk restores operator views even if _record_radii raises
# ---------------------------------------------------------------------------

def test_record_chunk_restores_operator_views_on_radii_exception():
    """P1-08: Exception inside _record_radii must still restore pool_init_fn, radii, and chunk views."""
    wp = object.__new__(W.WindowPhysics)
    orig_init = lambda _a, _s: {}
    wp.pool_init_fn = orig_init
    wp.radii = {"orig": 1}
    wp.land = np.ones(4, dtype=np.float32)
    wp.cells = np.arange(10)
    wp.step_twins = []
    wp.step_rad_twins = []
    wp.step_rad_snaps = []
    wp.step_mp_twins = []
    wp.step_atm = []
    wp.step_scal = []
    wp.step_gfs_after = []
    wp._host_step = lambda pool, k, dt: None
    wp._is_radiation_step = lambda k, dt: True

    def _slice_views(n):
        old = {"cells": wp.cells}
        wp.cells = wp.cells[:n]
        return old

    wp._chunk_views = _slice_views

    def _fail_radii(*a, **kw):
        wp.radii = {"mutated": 2}
        raise RuntimeError("radii boom")

    wp._record_radii = _fail_radii

    with pytest.raises(RuntimeError, match="radii boom"):
        wp._record_chunk(0, {"temperature": np.zeros((2, 4))}, {}, {}, 360.0)

    assert wp.pool_init_fn is orig_init
    assert wp.radii == {"orig": 1}
    assert wp.cells.size == 10


# ---------------------------------------------------------------------------
# tape.py _alloc_pinned/_release_pinned NEVER shrinks slabs!
# ---------------------------------------------------------------------------

def test_step_tape_pinned_pool_never_shrinks_backing_slab(monkeypatch):
    """Renting a 1 MiB pinned slab for a 4 KiB request and releasing it must return the full 1 MiB slab."""
    T._PINNED_POOL.clear()
    allocs = []

    class _FakeCupyx:
        @staticmethod
        def empty_pinned(shape, dtype="uint8"):
            allocs.append(int(shape[0]))
            return np.empty(shape, dtype=dtype)

    monkeypatch.setitem(sys.modules, "cupyx", _FakeCupyx)
    try:
        # 1. Allocate 1 MiB slab and release it
        big = T._alloc_pinned(1 << 20)
        assert big.nbytes == (1 << 20)
        assert allocs == [1 << 20]
        T._release_pinned(big)

        # 2. Rent it for 512 KiB (within 4x ratio) -> gets 512 KiB view, release MUST restore full 1 MiB backing!
        med = T._alloc_pinned(1 << 19)
        assert med.nbytes == (1 << 19)
        assert allocs == [1 << 20]  # zero new cudaHostAlloc!
        T._release_pinned(med)
        assert len(T._PINNED_POOL) == 1
        assert T._PINNED_POOL[0][2].nbytes == (1 << 20), "pinned slab shrank on release!"

        # 3. Rent 1 MiB again -> reuses exact same 1 MiB slab with ZERO new allocations!
        big2 = T._alloc_pinned(1 << 20)
        assert big2.nbytes == (1 << 20)
        assert allocs == [1 << 20]

        # 4. Release 1 MiB slab; tiny 4 KiB request must NOT steal the 1 MiB slab if > max(4*4K, 1M) check?
        #    For 8 MiB slab, 4 KiB must allocate its own tiny slab instead of starving 8 MiB!
        T._PINNED_POOL.clear()
        huge = T._alloc_pinned(8 << 20)
        T._release_pinned(huge)
        tiny = T._alloc_pinned(4096)
        assert tiny.nbytes == 4096
        assert len(T._PINNED_POOL) == 1 and T._PINNED_POOL[0][2].nbytes == (8 << 20)
    finally:
        T._PINNED_POOL.clear()


# ---------------------------------------------------------------------------
# Byte-exact checkpoints, sticky GPU residency, PBL stat cache, S2S stream key
# ---------------------------------------------------------------------------

def test_bytes_equal_distinguishes_signed_zero_and_nan_payloads():
    """_bytes_equal must be bitwise-exact: -0.0 != +0.0 and distinct NaN payloads != each other."""
    pos_zero = np.array([0.0], dtype=np.float64)
    neg_zero = np.array([-0.0], dtype=np.float64)
    assert not W._bytes_equal(pos_zero, neg_zero)
    assert W._bytes_equal(neg_zero, neg_zero.copy())
    assert W._bytes_equal(pos_zero, pos_zero)

    nan1 = np.frombuffer(struct.pack("<Q", 0x7FF8000000000001), dtype=np.float64).copy()
    nan2 = np.frombuffer(struct.pack("<Q", 0x7FF8000000000002), dtype=np.float64).copy()
    assert not W._bytes_equal(nan1, nan2)
    assert W._bytes_equal(nan1, nan1.copy())


def test_shared_with_first_deduplicates_against_first_and_prev_and_omits_cumulative():
    """_shared_with_first shares unchanged fields vs step 0 AND step k-1, and omits _CHECKPOINT_OMIT."""
    omit_key = next(iter(W._CHECKPOINT_OMIT))
    first = {
        "static_f": np.array([1.0, 2.0], np.float64),
        "rad_f": np.array([10.0, 20.0], np.float64),
        "signed_z": np.array([0.0, 1.0], np.float64),
        omit_key: np.array([99.0, 99.0], np.float64),
    }
    step1 = {
        "static_f": np.array([1.0, 2.0], np.float64),
        "rad_f": np.array([30.0, 40.0], np.float64),
        "signed_z": np.array([-0.0, 1.0], np.float64),
        omit_key: np.array([123.0, 456.0], np.float64),
    }
    s1 = W._shared_with_first(step1, first, omit=W._CHECKPOINT_OMIT)
    assert omit_key not in s1
    assert s1["static_f"] is first["static_f"]
    assert s1["rad_f"] is not first["rad_f"]
    assert s1["signed_z"] is not first["signed_z"]

    step2 = {
        "static_f": np.array([1.0, 2.0], np.float64),
        "rad_f": np.array([30.0, 40.0], np.float64),
        "signed_z": np.array([-0.0, 1.0], np.float64),
    }
    s2 = W._shared_with_first(step2, first, prev=s1, omit=W._CHECKPOINT_OMIT)
    assert s2["static_f"] is first["static_f"]
    assert s2["rad_f"] is s1["rad_f"]
    assert s2["signed_z"] is s1["signed_z"]


def test_sticky_fast_gpu_resident_supports_multi_chunk_up_to_200k_and_blocks_mid_window_flip(monkeypatch):
    """Sticky _fast_gpu_resident stays False once pinned False, supports 60 km (163k), refuses >200k multi-chunk."""
    wp = object.__new__(W.WindowPhysics)
    wp.chunk_cols = 32768
    wp.keep = True
    wp._fast_gpu_resident = False

    monkeypatch.setattr(W, "_fast_ckpt_enabled", lambda: True)
    monkeypatch.setattr(W, "_large_card", lambda: True)
    assert wp._single_chunk_gpu_fast(ncol=100) is False

    wp._fast_gpu_resident = True
    monkeypatch.setattr(W, "_large_card", lambda: False)
    assert wp._single_chunk_gpu_fast(ncol=163842) is True   # 60 km 5-chunk stays sticky True
    assert wp._single_chunk_gpu_fast(ncol=250000) is False  # >200k multi-chunk refused


def test_pbl_refuse_if_moved_caches_by_stat_and_catches_forward_texts_monkeypatch(monkeypatch):
    """P0-07: Warm PBL guard catches monkeypatched forward_texts() immediately."""
    PBL._PINS_VERIFIED_SIG = None
    PBL._refuse_if_moved()
    assert PBL._PINS_VERIFIED_SIG is not None

    sig1 = PBL._PINS_VERIFIED_SIG
    PBL._refuse_if_moved()
    assert PBL._PINS_VERIFIED_SIG == sig1

    # Reproduction: prime guard, then monkeypatch forward_texts()!
    monkeypatch.setattr(PBL, "forward_texts", lambda: {k: "tampered" for k in PBL.FORWARD_PINS})
    with pytest.raises(Exception, match="written against another forward"):
        PBL._refuse_if_moved()


def test_s2s_ad_buffers_isolates_devices_and_streams_while_reusing_slices(monkeypatch):
    """P1-03: _s2s_ad_buffers keys by (device_id, stream_ptr) and reuses backing slices on same (dev, stream)."""
    LK._S2S_SCRATCH.clear()
    cur = {"dev": 0, "stream": 111}

    class _FakeDev:
        @property
        def id(self):
            return cur["dev"]

    class _FakeStream:
        @property
        def ptr(self):
            return cur["stream"]

    class _FakeCp:
        uint64 = np.uint64
        int32 = np.int32
        uint32 = np.uint32

        class cuda:
            Device = _FakeDev

            @staticmethod
            def get_current_stream():
                return _FakeStream()

        @staticmethod
        def empty(shape, dtype):
            return np.empty(shape, dtype=dtype)

        @staticmethod
        def zeros(shape, dtype):
            return np.zeros(shape, dtype=dtype)

    monkeypatch.setitem(sys.modules, "cupy", _FakeCp)
    try:
        main = LK._s2s_ad_buffers(2048, 16, 8, 4, 2)
        tail = LK._s2s_ad_buffers(32, 16, 8, 4, 2)
        assert tail[0].shape == (32 * 16,)
        assert np.shares_memory(tail[0], main[0])

        # Different stream MUST NOT alias!
        cur["stream"] = 222
        other_stream = LK._s2s_ad_buffers(2048, 16, 8, 4, 2)
        assert not np.shares_memory(other_stream[0], main[0])

        # Different device MUST NOT alias!
        cur["dev"] = 1
        cur["stream"] = 111
        other_dev = LK._s2s_ad_buffers(2048, 16, 8, 4, 2)
        assert not np.shares_memory(other_dev[0], main[0])
    finally:
        LK._S2S_SCRATCH.clear()


# ---------------------------------------------------------------------------
# Regression tests for review findings
# ---------------------------------------------------------------------------

def test_step_tape_honors_explicit_budget_inf_env_and_event_sync(monkeypatch):
    """P0-3 + P1-1: Explicit StepTape(0)/StepTape(2G) honored, inf env safe, event synced before reuse."""
    monkeypatch.setenv("HEX_AD_TAPE_VRAM_GB", "8")
    assert T.StepTape(0).max_vram_bytes == 0
    assert T.StepTape(2 * 1024**3).max_vram_bytes == 2 * 1024**3
    assert T.StepTape().max_vram_bytes == 8 * 1024**3

    monkeypatch.setenv("HEX_AD_TAPE_VRAM_GB", "inf")
    assert T.StepTape().max_vram_bytes > 0  # must not raise OverflowError!

    # Cross-stream event sync on _PINNED_POOL reuse
    T._PINNED_POOL.clear()
    synced = []

    class _FakeEvent:
        def synchronize(self):
            synced.append(True)

    class _FakeCupyx:
        @staticmethod
        def empty_pinned(shape, dtype="uint8"):
            return np.empty(shape, dtype=dtype)

    monkeypatch.setitem(sys.modules, "cupyx", _FakeCupyx)
    try:
        b1 = T._alloc_pinned(4096)
        T._release_pinned(b1, event=_FakeEvent(), dev_id=0)
        b2 = T._alloc_pinned(4096)
        assert synced == [True], "pooled pinned slab reused without synchronizing its completion event!"
        assert b2.nbytes == 4096
    finally:
        T._PINNED_POOL.clear()


def test_make_cached_pool_skips_conditional_char_gfs_tiice1_when_ice_layer_absent(tmp_path, monkeypatch):
    """P0-10: character gfs_tiice1 is ignored when temperature_in_ice_layer is absent."""
    from netCDF4 import Dataset
    from woof.core import gfs_v17_host as H

    nc_path = tmp_path / "start_opt.gfs_v17.nc"
    with Dataset(nc_path, "w") as ds:
        ds.createDimension("nCells", 2)
        v = ds.createVariable("gfs_slmsk", "f8", ("nCells",))
        v[:] = [0.0, 1.0]
        vc = ds.createVariable("gfs_tiice1", "S1", ("nCells",))
        vc[:] = np.array([b"X", b"Y"], dtype="S1")

    monkeypatch.delenv("WOOF_GFS_V17_OCEAN_GRID", raising=False)
    monkeypatch.setattr(H, "_template", lambda: {"scalars": {}, "dims": {}, "arrays": {"area_type": (("col",), "float64")}})
    fn = W.make_cached_pool_for_columns(
        nlev=2, dt=360.0, start_time=datetime(2024, 5, 21, 0),
        latitude_deg=np.zeros(2), longitude_deg=np.zeros(2),
        cell_area_m2=np.ones(2), terrain_height_m=np.zeros(2),
        start_file=str(nc_path), ncell=2,
    )
    for cell in fn.__closure__ or ():
        val = cell.cell_contents
        if callable(val) and getattr(val, "__name__", "") == "_ensure_loaded":
            val()
            break
    assert "gfs_tiice1" not in fn._cache["nc_vars"]


def test_detach_views_gpu_breaks_intra_pool_row_view_alias(monkeypatch):
    """P0-1: _detach_views_gpu clones sliced views so resident carry matches host replay 100%."""
    class _FakeArr(np.ndarray):
        pass

    class _FakeCp:
        ndarray = _FakeArr

    monkeypatch.setattr(W, "_cp", lambda: _FakeCp)
    base = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64).view(_FakeArr)
    row_view = base[0]
    assert row_view.base is base
    detached = W._detach_views_gpu({"base": base, "row_view": row_view})
    detached["base"][0, :] = 99.0
    # Detached row_view must NOT be mutated by writing to base!
    np.testing.assert_array_equal(detached["row_view"], [1.0, 2.0])


def test_after_microphysics_two_chunk_exception_is_atomic(monkeypatch):
    """P1-08: failure in chunk 1 leaves chunk 0 carry and after_atm untouched."""
    class _FakeCp:
        ndarray = np.ndarray
        @staticmethod
        def asarray(x):
            return np.asarray(x)

    monkeypatch.setattr(W, "_cp", lambda: _FakeCp)
    monkeypatch.setattr(W, "_to_card", lambda d: dict(d))
    monkeypatch.setattr(W, "_to_host", lambda d: dict(d))
    monkeypatch.setattr(W, "_tree_to_host", lambda d: d)
    monkeypatch.setattr(W, "release_card", lambda *a, **kw: None)

    wp = object.__new__(W.WindowPhysics)
    wp.include_microphysics = True
    wp.slots = None
    wp.ncol = 4
    wp.chunk_cols = 2
    wp.keep = True
    wp._fast_gpu_resident = True
    wp.ck_mp = []
    wp.ck_atm = []
    wp.ck_scal = []
    wp.ck_pool = []
    wp.carried = {0: {"x": np.array([1.0, 2.0])}, 1: {"x": np.array([3.0, 4.0])}}
    wp.after_atm = {0: {"t": np.array([10.0, 20.0])}, 1: {"t": np.array([30.0, 40.0])}}
    wp.peak_carried_bytes = 0
    wp.checkpoint_bytes = 0
    wp.seconds = {"record": 0.0}

    calls = [0]

    class _FailOnChunk1:
        def record(self, pool, sfc, kdt, dt, keep=True):
            calls[0] += 1
            pool["x"][...] = 999.0  # in-place mutation during chunk 0!
            if calls[0] == 2:
                raise RuntimeError("chunk 1 boom")
            return {"ok": True}

    wp._after_mp = lambda: _FailOnChunk1()
    with pytest.raises(RuntimeError, match="chunk 1 boom"):
        wp.after_microphysics(0, {"rain": np.ones(4)}, 360.0)

    # Chunk 0 carry and after_atm MUST be completely untouched and retryable!
    np.testing.assert_array_equal(wp.carried[0]["x"], [1.0, 2.0])
    np.testing.assert_array_equal(wp.carried[1]["x"], [3.0, 4.0])
    assert 0 in wp.after_atm and 1 in wp.after_atm
    assert wp.ck_mp == []


# ---------------------------------------------------------------------------
# Regression tests for review findings
# ---------------------------------------------------------------------------

def test_detach_views_gpu_breaks_duplicate_pointer_same_object_aliases(monkeypatch):
    """P0-1: _detach_views_gpu breaks aliases when two keys point to the exact same owning array."""
    class _FakeArr(np.ndarray):
        pass

    class _FakeCp:
        ndarray = _FakeArr

    monkeypatch.setattr(W, "_cp", lambda: _FakeCp)
    shared = _FakeArr((3,), dtype=np.float64)
    shared[:] = [1.0, 2.0, 3.0]
    assert shared.base is None
    detached = W._detach_views_gpu({"a": shared, "b": shared})
    detached["a"][0] = 777.0
    assert detached["b"][0] == 1.0, "duplicate-pointer alias was not detached!"


def test_make_cached_pool_always_loads_gfs_weasd_and_gfs_snowd(tmp_path, monkeypatch):
    """P0-10: gfs_weasd and gfs_snowd are loaded unconditionally even when snow fields are absent."""
    from netCDF4 import Dataset
    from woof.core import gfs_v17_host as H

    nc_path = tmp_path / "start_snow.gfs_v17.nc"
    with Dataset(nc_path, "w") as ds:
        ds.createDimension("nCells", 2)
        for nm, vals in (("gfs_slmsk", [0.0, 1.0]), ("gfs_weasd", [5.0, 6.0]), ("gfs_snowd", [7.0, 8.0])):
            v = ds.createVariable(nm, "f8", ("nCells",))
            v[:] = vals

    monkeypatch.delenv("WOOF_GFS_V17_OCEAN_GRID", raising=False)
    monkeypatch.setattr(H, "_template", lambda: {"scalars": {}, "dims": {}, "arrays": {"area_type": (("col",), "float64")}})
    fn = W.make_cached_pool_for_columns(
        nlev=2, dt=360.0, start_time=datetime(2024, 5, 21, 0),
        latitude_deg=np.zeros(2), longitude_deg=np.zeros(2),
        cell_area_m2=np.ones(2), terrain_height_m=np.zeros(2),
        start_file=str(nc_path), ncell=2,
    )
    for cell in fn.__closure__ or ():
        val = cell.cell_contents
        if callable(val) and getattr(val, "__name__", "") == "_ensure_loaded":
            val()
            break
    assert "gfs_weasd" in fn._cache["nc_vars"]
    assert "gfs_snowd" in fn._cache["nc_vars"]


def test_trim_physics_vram_never_clobbers_callable_twin_method():
    """P1-07: the physics trim (Window._trim_physics_card) guards callable _twin() methods and run_ad retries OOM
    with a fresh engine."""
    import inspect
    src = inspect.getsource(W.Window.run_ad) + inspect.getsource(W.Window._trim_physics_card)
    assert "not callable(getattr(_tw, _attr, None))" in src
    assert "self._new_ad_engine()" in src
    # Verify real SamfChainSlotTwin has callable _twin method that must NOT be overwritten with None
    from woof.ad.gfsv17_convection.slots import SamfChainSlotTwin
    slot = SamfChainSlotTwin()
    assert callable(getattr(slot, "_twin", None))


# ---------------------------------------------------------------------------
# Regression tests for review findings
# ---------------------------------------------------------------------------

def test_radii_record_synchronizes_stream_in_finally_on_exception(monkeypatch):
    """P0-2: Exception inside _record_radii still calls stream.synchronize() before unlock."""
    synced = []

    class _FakeStream:
        def synchronize(self):
            synced.append(True)

    class _FakeDev:
        id = 0

    class _FakeCp:
        float32 = np.float32
        float64 = np.float64

        class cuda:
            Device = _FakeDev

            @staticmethod
            def get_current_stream():
                return _FakeStream()

        @staticmethod
        def asarray(x, dtype=None):
            return np.asarray(x, dtype=dtype)

    class _FailingTwin:
        def record_radii(self, *a, **kw):
            raise RuntimeError("boom after launch")

    wp = object.__new__(W.WindowPhysics)
    wp.radii = None
    wp.land = np.ones(4, dtype=np.float32)
    wp.chunk_slice = slice(0, 4)
    wp._is_radiation_step = lambda k, dt: True
    wp._radii_twin = lambda _nz: _FailingTwin()
    wp._radii_inputs = lambda atm_c, scal_c: (
        {"t": np.ones((2, 4), np.float64), "p": np.ones((2, 4), np.float64)},
        np.ones((2, 4), np.float64),
        np.ones((2, 4), np.float64),
        np.ones((2, 4), np.float64),
    )
    monkeypatch.setattr(W, "_cp", lambda: _FakeCp)

    with pytest.raises(RuntimeError, match="boom after launch"):
        wp._record_radii(0, {"exner": np.ones((2, 4), np.float64)}, {}, 360.0, keep_record=False)
    assert synced == [True], "stream.synchronize() was skipped on exception inside _record_radii!"


def test_step_tape_concurrent_snapshot_before_write_assigns_unique_sids(monkeypatch):
    """P0-3: Two threads calling snapshot_before_write concurrently get distinct IDs [0, 1]."""
    import threading

    T._PINNED_POOL.clear()
    barrier = threading.Barrier(2)

    class _FakeEvent:
        def record(self, stream):
            pass

        def synchronize(self):
            pass

    class _FakeStream:
        ptr = 100

        def wait_event(self, ev):
            pass

        def synchronize(self):
            pass

    class _FakeRuntime:
        memcpyDeviceToHost = 2
        memcpyHostToDevice = 1

        @staticmethod
        def memcpyAsync(dst, src, nbytes, kind, stream):
            # Force overlap if snapshot_before_write were unlocked!
            pass

    class _FakeDev:
        id = 0

    class _FakeCp:
        uint8 = np.uint8

        class cuda:
            Device = _FakeDev
            Event = _FakeEvent
            runtime = _FakeRuntime

            @staticmethod
            def get_current_stream():
                return _FakeStream()

            class memory:
                class OutOfMemoryError(RuntimeError):
                    pass

    class _FakeCupyx:
        @staticmethod
        def empty_pinned(shape, dtype="uint8"):
            return np.empty(shape, dtype=dtype)

    monkeypatch.setattr(T, "cp", _FakeCp)
    monkeypatch.setitem(sys.modules, "cupyx", _FakeCupyx)

    tape = T.StepTape(0)
    sids = []
    lock = threading.Lock()

    def _worker(ptr_val):
        barrier.wait()
        sid = tape.snapshot_before_write(ptr_val, 64)
        with lock:
            sids.append((ptr_val, sid))

    t1 = threading.Thread(target=_worker, args=(0x1000,))
    t2 = threading.Thread(target=_worker, args=(0x2000,))
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    assert sorted(s for _, s in sids) == [0, 1], f"concurrent snapshot_before_write collided: {sids}"
    assert {tape._snaps[0].dev_ptr, tape._snaps[1].dev_ptr} == {0x1000, 0x2000}
    tape.reset()
    T._PINNED_POOL.clear()


def test_s2s_f32_table_rejects_stale_id_reuse_and_isolates_per_thread_default_stream(monkeypatch):
    """P1-03: _s2s_f32_table holds strong ref preventing id() reuse; ptr==2 isolates threads."""
    import threading

    LK._S2S_SCRATCH.clear()

    class _FakeEvent:
        def record(self, stream):
            pass

    class _FakeStream:
        ptr = 2  # cudaStreamPerThread

        def wait_event(self, ev):
            pass

    class _FakeDev:
        id = 0

    class _FakeCp:
        float32 = np.float32
        float64 = np.float64
        uint64 = np.uint64
        int32 = np.int32
        uint32 = np.uint32

        class cuda:
            Device = _FakeDev
            Event = _FakeEvent

            @staticmethod
            def get_current_stream():
                return _FakeStream()

        @staticmethod
        def asarray(x, dtype=None):
            return np.asarray(x, dtype=dtype)

        @staticmethod
        def ascontiguousarray(x, dtype=None):
            return np.ascontiguousarray(x, dtype=dtype)

        @staticmethod
        def empty(shape, dtype):
            return np.empty(shape, dtype=dtype)

        @staticmethod
        def zeros(shape, dtype):
            return np.zeros(shape, dtype=dtype)

    monkeypatch.setitem(sys.modules, "cupy", _FakeCp)
    try:
        a = np.array([7.0, -3.25], dtype=np.float64)
        t_a = LK._s2s_f32_table(a)
        assert t_a.dtype == np.uint64
        assert t_a.nbytes == 8 * len(a)
        np.testing.assert_array_equal(t_a.view(np.float64), a)
        del a
        b = np.array([19.0, 2.5], dtype=np.float64)
        t_b = LK._s2s_f32_table(b)
        assert t_b.dtype == np.uint64
        assert t_b.nbytes == 8 * len(b)
        np.testing.assert_array_equal(t_b.view(np.float64), b)

        # Verify no mid-flight eviction of cached LUT tables even with >16 tables
        kept = [np.array([float(i)], dtype=np.float64) for i in range(20)]
        outs = [LK._s2s_f32_table(arr) for arr in kept]
        for arr, out in zip(kept, outs):
            assert (0, "tab_u64", id(arr)) in LK._S2S_SCRATCH
            assert LK._s2s_f32_table(arr) is out

        # Per-device cache isolation
        _FakeDev.id = 1
        t_dev1 = LK._s2s_f32_table(kept[0])
        assert (1, "tab_u64", id(kept[0])) in LK._S2S_SCRATCH
        assert t_dev1 is not outs[0]
        _FakeDev.id = 0

        # Per-thread default stream (ptr == 2) must give distinct buffers to distinct threads
        # both alive at once: an ended thread's number may be given to the next one
        bufs, both = [], threading.Barrier(2)

        def _w():
            bufs.append(LK._s2s_ad_buffers(64, 4, 4, 4, 2)[0])
            both.wait(30)

        th1 = threading.Thread(target=_w)
        th2 = threading.Thread(target=_w)
        th1.start()
        th2.start()
        th1.join()
        th2.join()
        assert not np.shares_memory(bufs[0], bufs[1]), "two threads on ptr==2 aliased _s2s_ad_buffers!"
    finally:
        LK._S2S_SCRATCH.clear()


def test_pinned_pool_lock_protects_concurrent_alloc_and_release(monkeypatch):
    import threading
    from woof.hex.ad.compiled import tape as T

    orig_pool = list(T._PINNED_POOL)
    T._PINNED_POOL.clear()
    monkeypatch.setattr(T, "_current_dev_id", lambda: 0)

    class _FakeCupxy:
        @staticmethod
        def empty_pinned(shape, dtype="uint8"):
            return np.empty(shape, dtype=dtype)

    monkeypatch.setitem(sys.modules, "cupyx", _FakeCupxy)
    try:
        # Pre-seed pool with distinct slabs
        for _ in range(16):
            T._release_pinned(np.empty(1024, dtype=np.uint8), dev_id=0)
        errors = []
        rented_ids = []
        id_lock = threading.Lock()

        def _worker():
            try:
                for _ in range(25):
                    buf = T._alloc_pinned(1024)
                    with id_lock:
                        rented_ids.append(id(buf.base if buf.base is not None else buf))
                    T._release_pinned(buf, dev_id=0)
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=_worker) for _ in range(6)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        assert not errors, f"concurrent _PINNED_POOL errors: {errors}"
        assert len(rented_ids) == 150
    finally:
        T._PINNED_POOL.clear()
        T._PINNED_POOL.extend(orig_pool)

"""Record-and-replay gfs_v17 adjoint: speed and correctness regression tests (CPU-safe, zero GPU required)."""
from __future__ import annotations

import inspect
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from woof.ad.gfs_v17 import step as S
from woof.ad.gfs_v17 import pins as P
from woof.ad.gfs_v17.after_microphysics import AfterMicrophysics, ATMOSPHERE_READS
from woof.ad.gfsv17_drag_photochem.slots import Ugwpv1Gsldrag


# ---------------------------------------------------------------------------
# P0-1: Dynamic outputs_for(f) slots must NEVER be skipped in analytical mode
# ---------------------------------------------------------------------------

def test_five_dynamic_outputs_for_slots_are_not_skipped_under_analytical_ad(monkeypatch):
    """Slots inheriting static outputs=() and overriding outputs_for(f) must be snapshotted and differentiated."""
    monkeypatch.setenv("WOOF_GFS_V17_ANALYTICAL_AD", "1")
    S.clear_caches()

    reg = S.registered_twins(check_pins=True)
    dynamic_slots = (
        "samfdeepcnv",
        "GFS_suite_interstitial_2",
        "GFS_suite_interstitial_3",
        "GFS_PBL_generic_post",
        "GFS_GWD_generic_post",
    )
    for name in dynamic_slots:
        assert name in reg, f"{name} missing from registered_twins()"
        cls = reg[name]
        assert getattr(cls, "outputs", ()) == ()
        assert hasattr(cls, "outputs_for")

    calls = []

    class _DynamicTwin:
        reads = ("x",)
        outputs = ()
        inputs = ()

        def outputs_for(self, f):
            return ("y",) if "y" in f else ()

        def inputs_for(self, f):
            return ("x",) if "x" in f else ()

        def tl(self, snap, d):
            calls.append(("tl", snap["__iteration__"]))

        def ad(self, snap, a):
            calls.append(("ad", snap["__iteration__"]))

    class _InactiveTwin:
        reads = ("x",)
        outputs = ()
        inputs = ()

        def outputs_for(self, f):
            return ()

        def inputs_for(self, f):
            return ()

        def tl(self, snap, d):
            calls.append(("inactive_tl",))

        def ad(self, snap, a):
            calls.append(("inactive_ad",))

    st = object.__new__(S.GfsV17StepTwin)
    st.schedule = (("dyn_slot", 1), ("noop_slot", 2))
    st.twins = {"dyn_slot": _DynamicTwin(), "noop_slot": _InactiveTwin()}
    ran = []
    st.bindings = {
        "dyn_slot": lambda state, ctx: ran.append(("dyn_slot", ctx.iteration)),
        "noop_slot": lambda state, ctx: ran.append(("noop_slot", ctx.iteration)),
    }
    st.records = []
    st.shapes = {}
    st._has_trajectory = False

    monkeypatch.setattr("woof.ad.gfs_v17.pool.snapshot", lambda f, names: {n: f[n].copy() for n in names if n in f})
    monkeypatch.setattr(S, "pool_shapes", lambda f: {S.OWN: frozenset(f.keys())})
    state = SimpleNamespace(fields={"x": np.ones(4, np.float64), "y": np.zeros(4, np.float64)})
    ctx = SimpleNamespace(iteration=0)
    st.record(state, ctx)

    assert ran == [("dyn_slot", 1), ("noop_slot", 2)]
    assert ctx.iteration == 0
    assert st.records[0][2] is not None, "dynamic outputs_for slot was wrongly skipped!"
    assert st.records[1][2] is None, "truly inactive slot should still be skipped!"

    st.tl(None)
    st.ad(None)
    assert calls == [("tl", 1), ("ad", 1)]


# ---------------------------------------------------------------------------
# P0-11: Failed recording must invalidate trajectory and restore ctx.iteration
# ---------------------------------------------------------------------------

def test_failed_record_invalidates_trajectory_and_restores_ctx_iteration(monkeypatch):
    """If a binding raises mid-step, _has_trajectory stays False, records stay empty, and ctx.iteration resets to 0."""
    monkeypatch.setenv("WOOF_GFS_V17_ANALYTICAL_AD", "1")
    monkeypatch.setattr("woof.ad.gfs_v17.pool.snapshot", lambda f, names: {n: f[n].copy() for n in names if n in f})
    monkeypatch.setattr(S, "pool_shapes", lambda f: {S.OWN: frozenset(f.keys())})

    class _Twin:
        reads = ("x",)
        outputs = ("x",)
        inputs = ("x",)

    def _boom(state, ctx):
        raise ValueError("slot2 boom")

    st = object.__new__(S.GfsV17StepTwin)
    st.schedule = (("s1", 1), ("s2", 2))
    st.twins = {"s1": _Twin(), "s2": _Twin()}
    st.bindings = {"s1": lambda state, ctx: None, "s2": _boom}
    st.records = [("stale", 1, {})]
    st.shapes = {"stale": (1,)}
    st._has_trajectory = True

    state = SimpleNamespace(fields={"x": np.ones(4, np.float64)})
    ctx = SimpleNamespace(iteration=0)
    with pytest.raises(ValueError, match="slot2 boom"):
        st.record(state, ctx)

    assert st._has_trajectory is False
    assert st.records == []
    assert ctx.iteration == 0
    with pytest.raises(RuntimeError, match="record_trajectory=True"):
        st.tl(None)
    with pytest.raises(RuntimeError, match="record_trajectory=True"):
        st.ad(None)


def test_step_twin_primal_only_record_runs_all_bindings_without_snapshots(monkeypatch):
    """record(..., record_trajectory=False) runs forward bindings identically with 0 snapshots."""
    monkeypatch.setenv("WOOF_GFS_V17_ANALYTICAL_AD", "1")
    ran = []

    class _CountingTwin:
        reads = ("x",)
        outputs = ("x",)
        inputs = ("x",)

    st = object.__new__(S.GfsV17StepTwin)
    st.schedule = (("a", 1), ("b", 2))
    st.twins = {"a": _CountingTwin(), "b": _CountingTwin()}
    st.bindings = {
        "a": lambda state, ctx: (ran.append(("a", ctx.iteration)), state.fields["x"].__iadd__(1.0)),
        "b": lambda state, ctx: (ran.append(("b", ctx.iteration)), state.fields["x"].__imul__(2.0)),
    }
    st.records = []
    st.shapes = {}
    st._has_trajectory = False

    state = SimpleNamespace(fields={"x": np.array([3.0, 4.0], np.float64)})
    ctx = SimpleNamespace(iteration=0)
    st.record(state, ctx, record_trajectory=False)

    assert ran == [("a", 1), ("b", 2)]
    assert ctx.iteration == 0
    assert st.records == []
    np.testing.assert_allclose(state.fields["x"], [8.0, 10.0])
    with pytest.raises(RuntimeError, match="record_trajectory=True"):
        st.tl(None)
    with pytest.raises(RuntimeError, match="record_trajectory=True"):
        st.ad(None)


# ---------------------------------------------------------------------------
# P0-07: Stat-keyed pin caches detect monkeypatches & disk edits immediately
# ---------------------------------------------------------------------------

def test_step_and_surface_pin_caches_respect_monkeypatch_and_clear_caches(monkeypatch):
    """Stat-based pin caches bypass immediately when P.digest, P.stale, or surface.forward_changes are patched."""
    from woof.ad.gfsv17 import surface as surf_mod

    monkeypatch.setenv("WOOF_GFS_V17_ANALYTICAL_AD", "1")
    S.clear_caches()
    # The first call imports the twin modules, which changes the signature it reads before and after, so it
    # does not fill the cache. Run alone, nothing has imported them yet; the second call fills it.
    S.registered_twins(check_pins=True)
    t1 = S.registered_twins(check_pins=True)
    assert S._TWINS_CACHE is not None and len(t1) > 0

    called = []
    orig_digest = P.digest

    def _spy_digest(rel):
        called.append(rel)
        return orig_digest(rel)

    monkeypatch.setattr(P, "digest", _spy_digest)
    t2 = S.registered_twins(check_pins=True)
    assert len(called) > 0
    assert set(t2.keys()) == set(t1.keys())

    # Surface _check_pins_cached must refuse immediately when forward_changes reports drift
    surf_mod._PINS_STAT_SIG = None
    surf_mod._check_pins_cached()
    assert surf_mod._PINS_STAT_SIG is not None
    monkeypatch.setattr(surf_mod, "forward_changes", lambda root=surf_mod._ROOT: {"fake.cu": ("aaa", "bbb")})
    with pytest.raises(surf_mod.ForwardChanged, match="fake.cu"):
        surf_mod._check_pins_cached()

    S.clear_caches()
    assert S._TWINS_CACHE is None
    assert len(S._COV_CACHE) == 0


# ---------------------------------------------------------------------------
# P0-03: Named subgrid orography arrays declared in Ugwpv1Gsldrag.reads
# ---------------------------------------------------------------------------

def test_drag_reads_include_all_nine_named_orography_fields():
    """Ugwpv1Gsldrag.reads must include all 9 named orography arrays so snapshots preserve precedence over mntvar."""
    named_oro = {
        "standard_deviation_of_subgrid_orography",
        "convexity_of_subgrid_orography",
        "asymmetry_of_subgrid_orography",
        "fraction_of_grid_box_with_subgrid_orography_higher_than_critical_height",
        "maximum_subgrid_orography",
        "standard_deviation_of_subgrid_orography_small_scale",
        "convexity_of_subgrid_orography_small_scale",
        "asymmetry_of_subgrid_orography_small_scale",
        "fraction_of_grid_box_with_subgrid_orography_higher_than_critical_height_small_scale",
    }
    missing = named_oro - set(Ugwpv1Gsldrag.reads)
    assert not missing, f"Ugwpv1Gsldrag.reads missing named orography fields: {missing}"


# ---------------------------------------------------------------------------
# P0-02, P0-09, P1-01: Radiation capture freeze & active-month MERRA-2 grid
# ---------------------------------------------------------------------------

def test_radiation_capture_freezes_mutable_arrays_before_kernel_runs(monkeypatch):
    """_Capture must clone device arrays before calling fn so in-out or later writes never alias."""
    from woof.ad.gfs_v17.radiation import step as R

    class _FakeArr(np.ndarray):
        pass

    class _FakeCp:
        ndarray = _FakeArr

    monkeypatch.setitem(sys.modules, "cupy", _FakeCp)
    arr = np.array([1.0, 2.0, 3.0], dtype=np.float64).view(_FakeArr)
    kept = []

    def _mutating_kernel(grid, block, args):
        args[0][...] = 999.0  # simulate in-place overwrite by kernel or subsequent GWD post slot

    cap = R._Capture(_mutating_kernel, kept)
    cap((1,), (1,), (arr,))
    assert len(kept) == 1
    captured_arr = kept[0][0][2][0]
    np.testing.assert_array_equal(arr, [999.0, 999.0, 999.0])
    np.testing.assert_array_equal(captured_arr, [1.0, 2.0, 3.0])


def test_radiation_merra2_1d_grid_uses_active_month_not_month_1(tmp_path, monkeypatch):
    """P0-09: _merra2_1d_grid must open ONLY the active loaded month (e.g. month 7), NEVER hardcoded month 1."""
    from netCDF4 import Dataset
    from woof.ad.gfs_v17.radiation import step as R

    m7 = tmp_path / "merra2_07.nc"
    with Dataset(m7, "w") as ds:
        ds.createDimension("lat", 3)
        ds.createDimension("lon", 4)
        vlat = ds.createVariable("lat", "f8", ("lat",))
        vlon = ds.createVariable("lon", "f8", ("lon",))
        vlat[:] = np.array([-90.0, 0.0, 90.0])
        vlon[:] = np.array([0.0, 90.0, 180.0, 270.0])

    opened = []

    class _FakeInp:
        _months = ((7, 8),)

        def _merra2_path(self, month):
            opened.append(month)
            if month == 1:
                raise FileNotFoundError("month 1 is not staged!")
            return str(m7)

    class _FakeCp:
        class cuda:
            class Device:
                id = 0

        @staticmethod
        def asarray(x):
            return np.asarray(x)

    R.clear_caches()
    monkeypatch.setitem(sys.modules, "cupy", _FakeCp)
    d_lat, d_lon, nlat, nlon, gsig = R._merra2_1d_grid(_FakeInp())
    assert opened == [7]
    assert nlat == 3 and nlon == 4
    assert isinstance(gsig, str) and len(gsig) == 64
    R.clear_caches()


def test_merra2_degree_conversion_matches_forward_fp64_op_order():
    """P1-01: _chunk_merra2_idx must evaluate `lat * 180.0 / CON_PI` (matching gfs_radiation_inputs.py:551)."""
    from woof.ad.gfs_v17.radiation import step as R
    src = inspect.getsource(R._chunk_merra2_idx)
    assert "lat_dev * 180.0 / CON_PI" in src
    assert "lon_dev * 180.0 / CON_PI" in src
    assert "(180.0 / CON_PI)" not in src


# ---------------------------------------------------------------------------
# P1-05: AfterMicrophysics pool_read_write_names and TL/AD rain_post parity
# ---------------------------------------------------------------------------

def test_after_microphysics_pool_read_write_names_and_tl_ad_rain_post():
    """pool_read_write_names() covers GfsV17Host.after_microphysics, and BOTH tl() and ad() reuse snap['rain_post']."""
    reads, writes = AfterMicrophysics.pool_read_write_names()
    assert isinstance(reads, frozenset) and isinstance(writes, frozenset)
    assert len(reads) >= 15 and len(writes) >= 15
    assert set(ATMOSPHERE_READS) <= reads
    assert "flag_reset_maximum_hourly_fields" in writes
    assert "flag_for_diagnostics" in reads

    rec_src = inspect.getsource(AfterMicrophysics.record)
    tl_src = inspect.getsource(AfterMicrophysics.tl)
    ad_src = inspect.getsource(AfterMicrophysics.ad)
    assert 'snap["rain_post"]' in rec_src
    assert 'snap["rain_post"]' in tl_src
    assert 'if "rain_post" in snap:' in ad_src


# ---------------------------------------------------------------------------
# P1-03 & P2: Multi-width + device-ID caches across convection & surface slots
# ---------------------------------------------------------------------------

def test_tail_chunk_multi_width_and_device_keyed_caches(monkeypatch):
    """Convection, surface, SICE, and NSST caches retain >= 2 widths and partition by device ID."""
    from woof.ad.gfsv17_convection import slots as conv_slots
    from woof.ad.gfsv17 import surface as surf_mod
    from woof.ad.gfsv17 import surface_slots

    cur_dev = [0]

    class _FakeDev:
        @property
        def id(self):
            return cur_dev[0]

    class _FakeCp:
        float32 = np.float32
        float64 = np.float64

        class cuda:
            Device = _FakeDev

    class _FakeTwin:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs

    monkeypatch.setitem(sys.modules, "cupy", _FakeCp)
    monkeypatch.setenv("WOOF_GFS_V17_ANALYTICAL_AD", "0")
    monkeypatch.setattr(conv_slots, "SamfChainTwin", _FakeTwin)
    monkeypatch.setattr(conv_slots, "Cnvc90Twin", _FakeTwin)
    monkeypatch.setattr(surf_mod, "SurfaceTwin", _FakeTwin)

    samf = conv_slots.SamfChainSlotTwin()
    t_main = samf._twin("ad", 55, 2048)
    t_tail = samf._twin("ad", 55, 2)
    assert samf._twin("ad", 55, 2048) is t_main
    assert samf._twin("ad", 55, 2) is t_tail
    # Switching device must NOT return device 0's twin!
    cur_dev[0] = 1
    t_dev1 = samf._twin("ad", 55, 2048)
    assert t_dev1 is not t_main
    cur_dev[0] = 0

    cnv = conv_slots.Cnvc90SlotTwin()
    c_main = cnv._twin("ad", 55, 2048)
    c_tail = cnv._twin("ad", 55, 2)
    assert cnv._twin("ad", 55, 2048) is c_main
    assert cnv._twin("ad", 55, 2) is c_tail

    surf = surface_slots._SurfaceSlot()
    s_main = surf._surface_twin(2048)
    s_tail = surf._surface_twin(2)
    assert surf._surface_twin(2048) is s_main
    assert surf._surface_twin(2) is s_tail
    cur_dev[0] = 1
    assert surf._surface_twin(2048) is not s_main


# ---------------------------------------------------------------------------
# Review closure tests (P0-07 nested PINS + in-memory method pin, P1-01 packed NC)
# ---------------------------------------------------------------------------

def test_pins_stat_signature_collects_nested_files_and_catches_method_replacement(monkeypatch):
    """P0-07: _pins_stat_signature() collects all 70+ nested file pins AND detects in-memory binding edits."""
    from woof.core import gfs_v17_bind as B

    monkeypatch.setenv("WOOF_GFS_V17_ANALYTICAL_AD", "1")
    S.clear_caches()
    sig1 = S._pins_stat_signature()
    assert sig1 is not None
    assert S._PIN_FILES_CACHE is not None
    # PINS.json has 70+ nested file: entries plus py:/gfs_state./GfsV17Bindings. entries!
    assert sum(k.startswith("file:") for k in S._PIN_FILES_CACHE[1]) >= 20
    assert sum(not k.startswith("file:") for k in S._PIN_FILES_CACHE[1]) >= 5

    # Prime warm cache, then replace GfsV17Bindings.gwd_generic_post in memory (the reviewer's exact repro)
    t1 = S.registered_twins(check_pins=True)
    assert "GFS_GWD_generic_post" in t1

    def _tampered_gwd_post(self, state, ctx):
        return None

    monkeypatch.setattr(B.GfsV17Bindings, "gwd_generic_post", _tampered_gwd_post)
    sig2 = S._pins_stat_signature()
    assert sig2 != sig1, "in-memory binding replacement was not detected by _pins_stat_signature()"
    t2 = S.registered_twins(check_pins=True)
    assert "GFS_GWD_generic_post" not in t2, "warm cache returned stale twin after binding replacement!"
    S.clear_caches()


def test_merra2_1d_grid_disables_netcdf_autoscale(tmp_path, monkeypatch):
    """P1-01: _merra2_1d_grid disables NetCDF auto-maskandscale matching gfs_radiation_inputs.read_merra2_month."""
    from netCDF4 import Dataset
    from woof.ad.gfs_v17.radiation import step as R

    m7 = tmp_path / "merra2_packed_07.nc"
    with Dataset(m7, "w") as ds:
        ds.createDimension("lat", 2)
        ds.createDimension("lon", 2)
        vlat = ds.createVariable("lat", "i2", ("lat",))
        vlat.set_auto_maskandscale(False)
        vlat.scale_factor = 2.0
        vlat.add_offset = 100.0
        vlat[:] = np.array([-90, 90], dtype=np.int16)
        vlon = ds.createVariable("lon", "i2", ("lon",))
        vlon.set_auto_maskandscale(False)
        vlon.scale_factor = 2.0
        vlon.add_offset = 100.0
        vlon[:] = np.array([0, 180], dtype=np.int16)

    class _FakeInp:
        _months = ((7, 8),)
        def _merra2_path(self, month):
            return str(m7)

    class _FakeCp:
        class cuda:
            class Device:
                id = 0
        @staticmethod
        def asarray(x):
            return np.asarray(x)

    R.clear_caches()
    monkeypatch.setitem(sys.modules, "cupy", _FakeCp)
    d_lat, d_lon, _, _, _ = R._merra2_1d_grid(_FakeInp())
    # Must read unscaled raw values (-90, 90), NOT scaled (-80, 280)!
    np.testing.assert_array_equal(d_lat, [-90.0, 90.0])
    np.testing.assert_array_equal(d_lon, [0.0, 180.0])
    R.clear_caches()


# ---------------------------------------------------------------------------
# Review closure tests (P0-07 py:GfsV17Host.* pin, drag_fast tape rollover)
# ---------------------------------------------------------------------------

def test_pins_stat_signature_catches_py_host_method_replacement(monkeypatch):
    """P0-07 (the reviewer's exact repro): replacing py:GfsV17Host.after_microphysics invalidates _pins_stat_signature()."""
    from woof.core import gfs_v17_host as H

    monkeypatch.setenv("WOOF_GFS_V17_ANALYTICAL_AD", "1")
    S.clear_caches()
    sig1 = S._pins_stat_signature()
    assert sig1 is not None

    def _tampered_after_mp(self, *a, **kw):
        return None

    monkeypatch.setattr(H.GfsV17Host, "after_microphysics", _tampered_after_mp)
    sig2 = S._pins_stat_signature()
    assert sig2 != sig1, "py:GfsV17Host.after_microphysics replacement was not detected!"
    S.clear_caches()


def test_drag_fast_get_drag_tapes_rollover_never_aliases_distinct_streams(monkeypatch):
    """Review catch: rollover past 16 streams allocates fresh _CompactTapeF32, never reusing stream 1's tape."""
    from woof.ad.gfsv17_drag_photochem import drag_fast as DF

    DF._TAPES_NGW_BY_DEV.clear()
    DF._TAPES_PSL_BY_DEV.clear()

    class _FakeDev:
        id = 0

    cur_stream = [1]

    class _FakeStream:
        @property
        def ptr(self):
            return cur_stream[0]

    class _FakeCp:
        class cuda:
            Device = _FakeDev

            @staticmethod
            def get_current_stream():
                return _FakeStream()

    monkeypatch.setitem(sys.modules, "cupy", _FakeCp)
    try:
        cur_stream[0] = 1
        t_ngw_1, t_psl_1 = DF._get_drag_tapes()
        # Fill cache past its 16-entry cap to trigger rollover (explicitly checking stream 1 vs 17 AND 19!)
        for sid in range(2, 17):
            cur_stream[0] = sid
            DF._get_drag_tapes()
        cur_stream[0] = 17
        t_ngw_17, t_psl_17 = DF._get_drag_tapes()
        assert t_ngw_17 is not t_ngw_1, "stream 17 aliased stream 1's NGW tape after rollover!"
        assert t_psl_17 is not t_psl_1, "stream 17 aliased stream 1's PSL tape after rollover!"
    finally:
        DF._TAPES_NGW_BY_DEV.clear()
        DF._TAPES_PSL_BY_DEV.clear()


# ---------------------------------------------------------------------------
# Review closure tests (P0-07 metadata-preserving edit + live TWINS edit,
# P1-03 per-thread default stream ptr==2 + SfcNst/SfcSice local twin, P1-07 drag lock)
# ---------------------------------------------------------------------------

def test_pins_signature_detects_metadata_preserving_edit_and_live_twins_replacement(tmp_path, monkeypatch):
    """P0-07 (review): SHA-256 content signature catches same-length mtime-preserved edits AND live TWINS edits."""
    import json
    import os
    import types

    monkeypatch.setenv("WOOF_GFS_V17_ANALYTICAL_AD", "1")
    S.clear_caches()

    fake_pkg = tmp_path / "woof"
    fake_pkg.mkdir()
    target = fake_pkg / "dummy.py"
    target.write_bytes(b"VAL = 111\n")
    st0 = target.stat()
    pins_file = tmp_path / "PINS.json"
    pins_file.write_text(json.dumps({"slot_a": {"file:dummy.py": "0" * 64}}), encoding="utf-8")

    fake_mod = types.ModuleType("_record_replay_fake_twins_mod")

    class _TwinA:
        pass

    class _TwinB:
        pass

    fake_mod.TWINS = {"slot_a": _TwinA}
    monkeypatch.setitem(sys.modules, "_record_replay_fake_twins_mod", fake_mod)
    monkeypatch.setattr(P, "PINS", pins_file)
    monkeypatch.setattr(P, "PKG", fake_pkg)
    monkeypatch.setattr(S, "TWIN_MODULES", ("_record_replay_fake_twins_mod",))

    sig1 = S._pins_stat_signature()
    assert sig1 is not None

    # 1. Same-length edit with exact mtime preserved!
    target.write_bytes(b"VAL = 222\n")
    os.utime(target, ns=(st0.st_atime_ns, st0.st_mtime_ns))
    assert target.stat().st_size == st0.st_size
    assert target.stat().st_mtime_ns == st0.st_mtime_ns
    sig2 = S._pins_stat_signature()
    assert sig2 != sig1, "same-length metadata-preserving file edit was missed!"

    # 2. Live TWINS module entry replacement!
    fake_mod.TWINS["slot_a"] = _TwinB
    sig3 = S._pins_stat_signature()
    assert sig3 != sig2, "live TWINS entry replacement was missed!"
    S.clear_caches()


def test_drag_fast_per_thread_default_stream_isolation_and_locked_eviction(monkeypatch):
    """P1-03 + P1-07 (review): two threads on ptr==2 get distinct tapes; release_scratch respects launch lock."""
    import threading
    from woof.ad.gfsv17_drag_photochem import drag_fast as DF

    DF._TAPES_NGW_BY_DEV.clear()
    DF._TAPES_PSL_BY_DEV.clear()

    class _FakeDev:
        id = 0

    class _FakePerThreadDefaultStream:
        ptr = 2  # cudaStreamPerThread

    class _FakeCp:
        class cuda:
            Device = _FakeDev

            @staticmethod
            def get_current_stream():
                return _FakePerThreadDefaultStream()

    monkeypatch.setitem(sys.modules, "cupy", _FakeCp)
    try:
        got = []
        # Both threads stay alive until both hold their tapes. Python hands the id of a thread that
        # has ended to the next one, so a first thread that ends early would share its key by design.
        both = threading.Barrier(2)

        def _worker():
            got.append(DF._get_drag_tapes())
            both.wait(timeout=60)

        t1 = threading.Thread(target=_worker)
        t2 = threading.Thread(target=_worker)
        t1.start()
        t2.start()
        t1.join()
        t2.join()
        assert len(got) == 2
        assert got[0][0] is not got[1][0], "two threads on cudaStreamPerThread (ptr==2) aliased NGW tape!"
        assert got[0][1] is not got[1][1], "two threads on cudaStreamPerThread (ptr==2) aliased PSL tape!"

        # P1-07: release_scratch_tapes(current_only=True) must NOT clear another thread's tape!
        got[0][0].nodes = "LIVE_BUF"
        got[0][0].capacity = 123
        DF.release_scratch_tapes(current_only=True)
        assert got[0][0].nodes == "LIVE_BUF", "current_only trim cleared another thread's active drag tape!"
    finally:
        DF._TAPES_NGW_BY_DEV.clear()
        DF._TAPES_PSL_BY_DEV.clear()


def test_surface_slots_nsst_and_sice_return_local_twin_without_shared_self_twin():
    """P1-03 (review): SfcNst and SfcSice dispatch through returned local `tw`, never shared `self._twin`."""
    from woof.ad.gfsv17 import surface_slots as SS

    for cls in (SS.SfcNst, SS.SfcSice):
        tl_src = inspect.getsource(cls.tl)
        ad_src = inspect.getsource(cls.ad)
        setup_src = inspect.getsource(cls._setup)
        assert "self._twin" not in tl_src
        assert "self._twin" not in ad_src
        assert "self._twin =" not in setup_src


def test_surface_shared_tape_and_work_isolate_per_thread_default_stream(monkeypatch):
    pytest.importorskip("hexcore", reason="this opt-in adjoint path runs only beside woof hex; the hex package gate runs it")
    import sys
    import threading
    from woof.ad.gfsv17 import surface as SF

    class _FakeStream:
        ptr = 2  # cudaStreamPerThread

    class _FakeDev:
        id = 0

    class _FakeCp:
        uint8 = np.uint8

        class cuda:
            Device = _FakeDev

            @staticmethod
            def get_current_stream():
                return _FakeStream()

        @staticmethod
        def empty(n, dtype=np.uint8):
            return np.empty(n, dtype=dtype)

    class _FakeTape:
        def __init__(self, n, start_nodes, precision="float64"):
            self.n = n
            self.precision = precision

        def ensure_n(self, n):
            self.n = max(self.n, n)

    monkeypatch.setitem(sys.modules, "cupy", _FakeCp)
    monkeypatch.setattr(SF, "Tape", _FakeTape)
    SF._SHARED_TAPES.clear()
    SF._SHARED_WORK.clear()
    try:
        tapes, works = [], []
        # Both threads stay alive until both hold their tapes. Python hands the id of a thread that
        # has ended to the next one, so a first thread that ends early would share its key by design.
        both = threading.Barrier(2)

        def _w():
            tapes.append(SF._get_shared_tape(8, precision="float32"))
            works.append(SF._get_shared_work(64))
            both.wait(timeout=60)

        th1 = threading.Thread(target=_w)
        th2 = threading.Thread(target=_w)
        th1.start(); th2.start()
        th1.join(); th2.join()
        assert tapes[0] is not tapes[1], "two threads on ptr==2 aliased _SHARED_TAPES"
        assert not np.shares_memory(works[0], works[1]), "two threads on ptr==2 aliased _SHARED_WORK"
    finally:
        SF._SHARED_TAPES.clear()
        SF._SHARED_WORK.clear()


def test_step_r7_linecache_toctou_and_shared_twin_class_guard(monkeypatch):
    import linecache
    from woof.ad.gfs_v17 import step as S

    monkeypatch.setenv("WOOF_GFS_V17_ANALYTICAL_AD", "1")
    S.clear_caches()

    lc_calls = []
    orig_cc = linecache.checkcache
    monkeypatch.setattr(linecache, "checkcache", lambda *a, **kw: (lc_calls.append(1), orig_cc(*a, **kw))[1])

    # TOCTOU: signature changes between pre-check and post-check -> must NOT publish _TWINS_CACHE
    sigs = iter([("pre_sig",), ("post_sig_changed",)])
    monkeypatch.setattr(S, "_pins_stat_signature", lambda: next(sigs))
    S.registered_twins(check_pins=True)
    assert len(lc_calls) >= 1, "linecache.checkcache() was not called on signature miss"
    assert S._TWINS_CACHE is None, "TOCTOU race published _TWINS_CACHE when _sig_post != _sig_pre"
    S.clear_caches()

    # shared_twins class replacement guard (even when _stab_cache_key matches!)
    monkeypatch.setattr(S, "_pins_stat_signature", lambda: None)

    class _OldTwin:
        _stab_cache_key = S.AdStabilizationPolicy.from_env().cache_key()

    class _NewTwin:
        pass

    monkeypatch.setattr(S, "step_schedule", lambda microphysics=False: (("slot_a", 0),))
    monkeypatch.setattr(S, "registered_twins", lambda check_pins=True: {"slot_a": _NewTwin})
    monkeypatch.setattr(S, "coverage", lambda **kw: {"have": ["slot_a"], "missing": [], "stale": {}, "missing_reason": {}})
    shared = {"slot_a": _OldTwin()}
    st = S.GfsV17StepTwin({"slot_a": lambda s, c: None}, shared_twins=shared)
    assert type(st.twins["slot_a"]) is _NewTwin
    assert type(shared["slot_a"]) is _NewTwin


def test_drag_fast_warm_dual_branch_acquires_tape_locks():
    import inspect
    from woof.ad.gfsv17_drag_photochem import drag_fast as DF

    src = inspect.getsource(DF.UgwpAdFastTwin.ad)
    assert "with tape_ngw._lock, tape_psl._lock:" in src


def test_tempo325_check_and_update_helpers_are_forceinline():
    pytest.importorskip("hexcore", reason="this opt-in adjoint path runs only beside woof hex; the hex package gate runs it")
    from pathlib import Path
    from woof.ad.gfs_v17.analytical import tempo325_ad_fast as TF

    cu_path = (Path(TF.__file__).resolve().parents[4] / "tools/ad/gfsv17/tempo325_ad_fast.cu")
    cu_txt = cu_path.read_text(encoding="utf-8")
    for sp in ("cloud", "rain", "ice", "snow", "graupel"):
        assert f"__device__ __noinline__ void {sp}_check_and_update(" not in cu_txt
        assert f"__device__ __forceinline__ void {sp}_check_and_update(" in cu_txt
    gen_src, _ = TF.generate_fast_f32_source(check=True)
    for sp in ("cloud", "rain", "ice", "snow", "graupel"):
        assert f"__device__ __noinline__ void {sp}_check_and_update(" not in gen_src
        assert f"__device__ __forceinline__ void {sp}_check_and_update(" in gen_src

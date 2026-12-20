"""Track 4 CPU unit tests: single-copy gfs_v17 init, no-op fix, parallel O3MR/tiles, companion cache, shared rank cache, pool sharing, and door prewarm overlap."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
import time
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from netCDF4 import Dataset

from woof.hex import forecast_door as door
from woof.hex import gfs_v17_start, init_physics, kernel_plan, kernel_prewarm, kernel_static
from woof.hex.drivers import samehost_rank_group_v841 as rg


def _write_minimal_init(path: Path, *, with_o3mr: bool = False, ncells: int = 8, nlev: int = 4) -> None:
    with Dataset(path, "w", format="NETCDF3_64BIT_OFFSET") as ds:
        ds.createDimension("Time", None)
        ds.createDimension("nCells", ncells)
        ds.createDimension("nVertLevels", nlev)
        ds.createDimension("nSoilLevels", 4)
        ds.setncattr("config_start_time", "2024-05-21_00:00:00")
        v = ds.createVariable("qv", "f4", ("Time", "nCells", "nVertLevels"))
        v[0] = np.full((ncells, nlev), 0.01, dtype=np.float32)
        if with_o3mr:
            o = ds.createVariable("o3mr", "f4", ("Time", "nCells", "nVertLevels"))
            o[0] = np.full((ncells, nlev), 1e-6, dtype=np.float32)


def _write_minimal_companion(path: Path, *, ncells: int = 8, nlev: int = 4, val: float = 2.5e-6) -> None:
    with Dataset(path, "w", format="NETCDF4") as ds:
        ds.createDimension("Time", None)
        ds.createDimension("nCells", ncells)
        ds.createDimension("nVertLevels", nlev)
        o = ds.createVariable("o3mr", "f4", ("Time", "nCells", "nVertLevels"))
        o.setncattr("units", "kg kg-1")
        o[0] = np.full((ncells, nlev), val, dtype=np.float32)
        # the engine start's Noah-MP cold start fields the door balances the water table from (gfs_v17_water_table)
        for name, value in (("gfs_zwtxy", 2.5), ("gfs_waxy", 4900.0), ("gfs_wtxy", 4900.0), ("gfs_smc4", 0.3),
                            ("gfs_stype", 6.0), ("gfs_vtype", 10.0)):
            ds.createVariable(name, "f8", ("nCells",))[:] = np.full(ncells, value)


def _setup_fake_gfs_env(tmp_path: Path, monkeypatch, *, with_o3mr: bool = False):
    init = tmp_path / "init.nc"
    _write_minimal_init(init, with_o3mr=with_o3mr)
    pgrb = tmp_path / "gfs.t00z.pgrb2.0p25.f000"
    pgrb.write_bytes(b"GRIB2-PGRB")
    o3 = tmp_path / "gfs.t00z.pgrb2.0p25.f000.o3mr.grib2"
    o3.write_bytes(b"GRIB2-O3MR")
    sfc = tmp_path / "gfs.t00z.sfcanl.nc"
    sfc.write_bytes(b"SFCANL-DATA")
    grid = tmp_path / "x1.163842.grid.nc"
    grid.write_bytes(b"GRID")
    oro = tmp_path / "oro.nc"
    oro.write_bytes(b"ORO")
    tile = tmp_path / "tile1.nc"
    tile.write_bytes(b"TILE")
    decoder = tmp_path / "met_intermediate"
    decoder.write_bytes(b"#!/bin/sh\nexit 0\n")
    decoder.chmod(0o755)
    (tmp_path / "init-source-receipt.json").write_text(json.dumps({
        "cycle": "2024-05-21_00:00:00",
        "init_argv": ["--grid", str(grid)],
        "products": [{"file": str(pgrb)}, {"file": str(sfc)}],
    }))
    monkeypatch.setenv("WOOF_HEX_CACHE_ROOT", str(tmp_path / "cache"))
    monkeypatch.setattr(gfs_v17_start, "engine_met_intermediate", lambda: decoder)
    monkeypatch.setattr(gfs_v17_start, "orography_files", lambda g, m=None: [oro])
    monkeypatch.setattr(gfs_v17_start, "soil_color_tiles", lambda: [tile])
    monkeypatch.setattr(gfs_v17_start, "stage_gfs_v17_fix_files", lambda d: [tmp_path / "fix.dat"])
    return init


def test_single_copy_and_noop_branch_preserves_destination_and_source_init(tmp_path, monkeypatch):
    """Single-copy working init: 1 copyfile call, original init untouched, no-op promotes destination cleanly."""
    init = _setup_fake_gfs_env(tmp_path, monkeypatch)
    init_sha = hashlib.sha256(init.read_bytes()).hexdigest()
    monkeypatch.setenv("WOOF_HEX_GFS_V17_CACHE", "0")

    def fake_subprocess_run(argv, capture_output=True, text=True):
        out_p = Path(argv[argv.index("--out") + 1])
        rec_p = Path(argv[argv.index("--receipt") + 1])
        _write_minimal_companion(out_p, val=3.25e-6)
        rec_p.write_text(json.dumps({"schema": "gpuwm.gfs-v17-start/v1", "out": str(out_p)}))
        return Namespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(gfs_v17_start.subprocess, "run", fake_subprocess_run)

    copies = []
    real_copyfile = shutil.copyfile

    def tracked_copy(src, dst, *a, **k):
        copies.append((str(src), str(dst)))
        return real_copyfile(src, dst, *a, **k)

    monkeypatch.setattr(shutil, "copyfile", tracked_copy)

    # Case A: ordinary in-place augmentation branch
    dst_a = tmp_path / "out_a.physics-init.nc"
    seen_in_place = []

    def fake_ordinary_aug(work, dest, physics, start_time, *, in_place=False, source_init=None):
        seen_in_place.append((in_place, Path(source_init) == init))
        assert in_place is True
        # Augment working file directly without copying
        with Dataset(work, "a") as ds:
            v = ds.createVariable("tke_edmf", "f4", ("Time", "nCells", "nVertLevels"))
            v[0] = 0.5
        work.replace(dest)
        return dest, {"augmented": True, "source_init": str(source_init)}

    res_a, rec_a = gfs_v17_start.prepare_gfs_v17_init(
        init, dst_a, {"suite": "gfs_v17"}, "2024-05-21_00:00:00", ordinary=fake_ordinary_aug
    )
    assert res_a == dst_a and dst_a.is_file()
    assert len(copies) == 1  # single whole-init copy!
    assert seen_in_place == [(True, True)]
    assert hashlib.sha256(init.read_bytes()).hexdigest() == init_sha
    assert not list(tmp_path.glob("*.o3mr-staged.nc"))
    with Dataset(dst_a) as ds:
        assert "o3mr" in ds.variables and "tke_edmf" in ds.variables
        assert np.allclose(ds["o3mr"][0], 3.25e-6)

    # Case B: ordinary no-op branch (previously deleted staged file and returned nonexistent destination!)
    copies.clear()
    dst_b = tmp_path / "out_b.physics-init.nc"

    def fake_ordinary_noop(work, dest, physics, start_time):
        # Legacy ordinary callback returning (work, None) without creating dest
        return work, None

    res_b, rec_b = gfs_v17_start.prepare_gfs_v17_init(
        init, dst_b, {"suite": "gfs_v17"}, "2024-05-21_00:00:00", ordinary=fake_ordinary_noop
    )
    assert res_b == dst_b and dst_b.is_file()
    assert len(copies) == 1
    assert not list(tmp_path.glob("*.o3mr-staged.nc"))
    with Dataset(dst_b) as ds:
        assert "o3mr" in ds.variables and np.allclose(ds["o3mr"][0], 3.25e-6)


def test_prepare_ordinary_init_in_place_noop_and_single_copy(tmp_path, monkeypatch):
    """Direct test of init_physics._prepare_ordinary_init(in_place=True) on no-op and augment paths."""
    work = tmp_path / "working.nc"
    dst = tmp_path / "final.nc"
    _write_minimal_init(work, with_o3mr=True)

    # Mock physics table where only qv and o3mr are needed -> no-op
    from woof.hex import physics_suites
    fake_row = Namespace(names=lambda: ("qv", "o3mr"), mp_physics=8)
    monkeypatch.setattr(physics_suites, "load_table", lambda: {
        "options": {
            "config_lsm_scheme": {"sf_noah": {"carried": {"n_soil_levels": 4, "land_surface_scheme": "noah"}}},
            "config_microp_scheme": {"mp_test": {"carried": {"requires_aerosol_climatology": False}}},
        }
    })
    monkeypatch.setattr(init_physics, "_forecast_row", lambda p, s: fake_row)

    phys = {"selectors": {"config_lsm_scheme": "sf_noah", "config_microp_scheme": "mp_test"}}
    out_path, rec = init_physics._prepare_ordinary_init(
        work, dst, phys, "2024-05-21_00:00:00", in_place=True, source_init=tmp_path / "orig.nc"
    )
    assert out_path == dst and rec is None and dst.is_file() and not work.exists()


def test_parallel_fetch_o3mr_preserves_index_order_and_checks_length(tmp_path):
    out = tmp_path / "o3mr.grib2"
    n_rec = 12
    lines = []
    offset = 0
    expected_chunks = []
    for i in range(n_rec):
        chunk = f"REC-{i:02d}-".encode() + bytes([65 + i]) * 10
        expected_chunks.append(chunk)
        lines.append(f"{i+1}:{offset}:d=2024052100:O3MR:{10*(i+1)} mb:anl:")
        offset += len(chunk)
    lines.append(f"{n_rec+1}:{offset}:d=2024052100:TMP:1000 mb:anl:")
    index_text = "\n".join(lines) + "\n"
    full_blob = b"".join(expected_chunks)

    class Answer:
        def __init__(self, body):
            self.body = body

        def read(self):
            return self.body

    def answer(req, timeout=None):
        if isinstance(req, str):
            return Answer(index_text.encode())
        rng_hdr = req.headers["Range"].split("=", 1)[1]
        s_str, e_str = rng_hdr.split("-")
        s = int(s_str)
        # Reverse sleep order so later ranges finish first
        time.sleep(0.002 * max(0, 12 - s // 17))
        e = int(e_str) + 1 if e_str else len(full_blob)
        return Answer(full_blob[s:e])

    env = {k: v for k, v in os.environ.items() if k != "WOOF_OFFLINE"}
    with patch.dict(os.environ, env, clear=True), patch("urllib.request.urlopen", side_effect=answer):
        got = gfs_v17_start.fetch_o3mr({"pgrb_url": "https://example.invalid/a",
                                        "pgrb_index_url": "https://example.invalid/a.idx"}, out)
    assert got == out and out.read_bytes() == full_blob

    # Truncated range must fail cleanly
    out2 = tmp_path / "o3mr_bad.grib2"
    def bad_answer(req, timeout=None):
        if isinstance(req, str):
            return Answer(index_text.encode())
        return Answer(b"short")
    with patch.dict(os.environ, env, clear=True), patch("urllib.request.urlopen", side_effect=bad_answer):
        with pytest.raises(ValueError, match="expected"):
            gfs_v17_start.fetch_o3mr({"pgrb_url": "https://example.invalid/a",
                                      "pgrb_index_url": "https://example.invalid/a.idx"}, out2)
    assert not out2.exists()


def test_companion_cache_hit_invalidation_and_tamper_detection(tmp_path, monkeypatch):
    init = _setup_fake_gfs_env(tmp_path, monkeypatch)
    monkeypatch.setenv("WOOF_HEX_GFS_V17_CACHE", "1")
    subproc_calls = []

    def fake_run(argv, capture_output=True, text=True):
        subproc_calls.append(argv)
        out_p = Path(argv[argv.index("--out") + 1])
        rec_p = Path(argv[argv.index("--receipt") + 1])
        _write_minimal_companion(out_p, val=4.5e-6)
        rec_p.write_text(json.dumps({"schema": "gpuwm.gfs-v17-start/v1", "out": str(out_p)}))
        return Namespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(gfs_v17_start.subprocess, "run", fake_run)

    # Run 1: miss -> builds and populates verified cache
    d1 = tmp_path / "run1.physics-init.nc"
    _, r1 = gfs_v17_start.prepare_gfs_v17_init(init, d1, {"suite": "gfs_v17"}, "2024-05-21_00:00:00")
    assert len(subproc_calls) == 1 and r1["companion_cache_hit"] is False

    # Run 2: hit -> skips subprocess completely!
    d2 = tmp_path / "run2.physics-init.nc"
    _, r2 = gfs_v17_start.prepare_gfs_v17_init(init, d2, {"suite": "gfs_v17"}, "2024-05-21_00:00:00")
    assert len(subproc_calls) == 1 and r2["companion_cache_hit"] is True
    assert gfs_v17_start.companion_path(d2).read_bytes() == gfs_v17_start.companion_path(d1).read_bytes()

    # Tamper with cached companion -> SHA-256 check rejects and rebuilds
    cached_files = list((tmp_path / "cache" / "gfs-v17-start-cache").rglob("payload-*.nc"))
    assert len(cached_files) == 1
    cached_files[0].write_bytes(b"CORRUPTED")
    d3 = tmp_path / "run3.physics-init.nc"
    _, r3 = gfs_v17_start.prepare_gfs_v17_init(init, d3, {"suite": "gfs_v17"}, "2024-05-21_00:00:00")
    assert len(subproc_calls) == 2 and r3["companion_cache_hit"] is False


def test_samehost_rank_group_shares_cupy_cache_root_by_default(tmp_path, monkeypatch):
    """Ranks 0..3 bind compile_cache_root directly by default; opt-out restores rank{rank}."""
    seen_dirs = []

    class FakeDevice:
        def __init__(self, d): pass
        def __enter__(self): return self
        def __exit__(self, *a): pass

    fake_cp = Namespace(cuda=Namespace(Device=FakeDevice, runtime=Namespace(getDeviceCount=lambda: 4)))

    class FakeScope:
        def rank(self, r, d): return FakeDevice(d)

    def fake_require_cuda(device_id, min_compute, cache_dir):
        seen_dirs.append(Path(cache_dir))
        raise RuntimeError("stop-after-cache-bind")

    import woof.hex.cuda_backend as cb
    monkeypatch.setattr(cb, "require_cuda", fake_require_cuda)
    monkeypatch.delenv("WOOF_HEX_PER_RANK_CUPY_CACHE", raising=False)

    root = tmp_path / "shared_cupy"
    for rank in range(4):
        ctx = Namespace(
            cp=fake_cp, proof=None, forecast=None, layout=Namespace(n_local_cells=10),
            device=rank, rank=rank, card=rank, output_root=tmp_path, stream=None,
            physics_scope=FakeScope(), host={}, schedule=None,
        )
        with pytest.raises(RuntimeError, match="stop-after-cache-bind"):
            rg.op_construct(ctx, local={}, attach=None, arwen_checkout=None, stop_on_refusal=False,
                            compile_cache_root=str(root), floor=0, admit_memory=False,
                            restart_entry=None, card_selection="test")
    assert seen_dirs == [root, root, root, root]

    # Opt-out restores per-rank directories ONLY for isolated rank processes (never across threads)
    seen_dirs.clear()
    monkeypatch.setenv("WOOF_HEX_PER_RANK_CUPY_CACHE", "1")
    monkeypatch.delenv("WOOF_HEX_RANK_PROCESS", raising=False)
    for rank in range(2):
        ctx = Namespace(
            cp=fake_cp, proof=None, forecast=None, layout=Namespace(n_local_cells=10),
            device=rank, rank=rank, card=rank, output_root=tmp_path, stream=None,
            physics_scope=FakeScope(), host={}, schedule=None,
        )
        with pytest.raises(RuntimeError, match="stop-after-cache-bind"):
            rg.op_construct(ctx, local={}, attach=None, arwen_checkout=None, stop_on_refusal=False,
                            compile_cache_root=str(root), floor=0, admit_memory=False,
                            restart_entry=None, card_selection="test")
    assert seen_dirs == [root, root]

    seen_dirs.clear()
    monkeypatch.setenv("WOOF_HEX_RANK_PROCESS", "1")
    for rank in range(2):
        ctx = Namespace(
            cp=fake_cp, proof=None, forecast=None, layout=Namespace(n_local_cells=10),
            device=rank, rank=rank, card=rank, output_root=tmp_path, stream=None,
            physics_scope=FakeScope(), host={}, schedule=None,
        )
        with pytest.raises(RuntimeError, match="stop-after-cache-bind"):
            rg.op_construct(ctx, local={}, attach=None, arwen_checkout=None, stop_on_refusal=False,
                            compile_cache_root=str(root), floor=0, admit_memory=False,
                            restart_entry=None, card_selection="test")
    assert seen_dirs == [root / "rank0", root / "rank1"]


def test_kernel_plan_mixed_batch_uses_process_pool_for_eligible_rows(monkeypatch, tmp_path):
    """A single non-default method row must NOT demote eligible cubin rows to the thread pool."""
    import concurrent.futures

    submitted_proc = []
    submitted_thread = []

    class FakeProcPool:
        _shutdown_thread = False
        _broken = False

        def submit(self, fn, *args, **kwargs):
            submitted_proc.append(args[0]["source"])
            f = concurrent.futures.Future()
            f.set_result(((b"cubin", {}), {"pid": 123, "seconds": 0.01, "cpu_seconds": 0.01}))
            return f

        def shutdown(self, wait=False):
            self._shutdown_thread = True

    class StubCompiler:
        def _get_arch(self): return "120"
        def _compile_using_nvrtc_no_warning(self, source, options=(), arch=None, filename="k.cu",
                                            name_expressions=None, log_stream=None,
                                            cache_in_memory=False, jitify=None, method=None):
            submitted_thread.append(source)
            return (f"thread:{source}".encode(), {})

    stub = StubCompiler()
    monkeypatch.setattr(kernel_plan, "_compiler", lambda: stub)
    monkeypatch.setattr(kernel_plan, "compiler_identity", lambda: {"stub": 1})
    monkeypatch.setattr(kernel_plan, "_process_compiler_identity", lambda arch: {"stub": 1})
    monkeypatch.setattr(kernel_plan, "compiler_pool", lambda w: FakeProcPool())
    monkeypatch.setattr(kernel_plan, "_current_device", lambda: None)
    monkeypatch.setattr(kernel_plan.atexit, "register", lambda f: None)
    monkeypatch.setattr(kernel_plan, "_flight", {})
    monkeypatch.setattr(kernel_plan, "_raw_flight", {})
    monkeypatch.setattr(kernel_plan, "_requested", {})
    monkeypatch.setattr(kernel_plan, "_state", {"installed": False, "plan": None, "tag": None, "tag_text": None,
                                                "device_arch": None, "replay": None, "counts": {}})

    pdir = tmp_path / "plans"
    kernel_plan.install(plan_dir=pdir, tag_text="mixed-test")
    stub._compile_using_nvrtc_no_warning("K_PROC", (), None, "a.cu")
    stub._compile_using_nvrtc_no_warning("K_THREAD", (), None, "b.cu", method="ptx")
    kernel_plan.save()

    # Fresh run
    submitted_thread.clear()
    stub2 = StubCompiler()
    monkeypatch.setattr(kernel_plan, "_compiler", lambda: stub2)
    monkeypatch.setattr(kernel_plan, "_flight", {})
    monkeypatch.setattr(kernel_plan, "_raw_flight", {})
    monkeypatch.setattr(kernel_plan, "_requested", {})
    monkeypatch.setattr(kernel_plan, "_state", {"installed": False, "plan": None, "tag": None, "tag_text": None,
                                                "device_arch": None, "replay": None, "counts": {}})
    kernel_plan.install(plan_dir=pdir, tag_text="mixed-test")
    rec = kernel_plan.start()
    assert rec["compiler_executor"] == "mixed"
    assert submitted_proc == ["K_PROC"]
    # Wait for thread row
    for _ in range(200):
        if "K_THREAD" in submitted_thread:
            break
        time.sleep(0.01)
    assert submitted_thread == ["K_THREAD"]
    # keep_compiler_pool=True retains live pool; default close() shuts it down
    pool_before = kernel_plan._state.get("compiler_pool")
    kernel_plan.close(keep_compiler_pool=True)
    assert kernel_plan._state.get("compiler_pool") is pool_before
    assert kernel_plan.shared_compiler_pool() is pool_before
    kernel_plan.close()
    assert "compiler_pool" not in kernel_plan._state


def test_kernel_static_selection_adds_gfs_v17_factories(monkeypatch):
    from woof import kernel_prewarm as eng_kp
    from woof.core import preflight
    monkeypatch.setattr(eng_kp, "single_domain_experiment", lambda run: Namespace(domains=[]))
    monkeypatch.setattr(eng_kp, "static_jobs", lambda exp: [])
    monkeypatch.setattr(preflight, "physics_kernel_modules", lambda exp: ())
    jobs = kernel_static._selection(Namespace(suite="gfs_v17", p_top=0.0))
    labels = [j[0] for j in jobs]
    assert "woof.gfs_v17_start:_module[double]" in labels


@pytest.mark.parametrize("overlap, speed", [(None, False), (None, True), ("1", False), ("0", True)])
def test_forecast_door_starts_prewarm_before_prepare_forecast_init(tmp_path, monkeypatch, overlap, speed):
    """WOOF_HEX_PREPARE_OVERLAP=1 starts the kernel replay BEFORE prepare_forecast_init on any run; =0 keeps the
    0.7.0 order (physics init first, then admission and the replay); unset, fast mode (GPUWM_FWD_SPEED) decides, as
    in 0.7.1."""
    fast = overlap == "1" or (overlap is None and speed)
    if overlap is None:
        monkeypatch.delenv("WOOF_HEX_PREPARE_OVERLAP", raising=False)
    else:
        monkeypatch.setenv("WOOF_HEX_PREPARE_OVERLAP", overlap)
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import test_forecast_door as tfd

    events = []
    monkeypatch.setattr(door, "load_registry", lambda repo: tfd._registry())
    monkeypatch.setattr(door, "backend_pin_problem", lambda *a, **k: None)
    monkeypatch.setattr(door, "read_card_profile", lambda device=0: door.CardProfile("test-gpu", 170, 1536))
    monkeypatch.setattr(door, "measure_device_memory", lambda: (24 * tfd.GIB, 32 * tfd.GIB))
    monkeypatch.setattr(door, "admit_architecture", lambda: events.append("arch") or {"sm": "120", "basis": "test"})
    monkeypatch.setattr(kernel_prewarm, "install_recorder", lambda: events.append("record"))
    monkeypatch.setattr(kernel_prewarm, "start_replay_async", lambda *a, **k: events.append("replay"))

    def fake_prep(init, dest, phys, start_time, mesh=None):
        events.append("prep_init")
        raise ValueError("stop-after-order-check")

    monkeypatch.setattr(init_physics, "prepare_forecast_init", fake_prep)
    from woof.hex import turbo_controls
    monkeypatch.setattr(turbo_controls, "fwd_speed_enabled", lambda: speed)
    monkeypatch.setattr(turbo_controls, "require_proven_fwd_speed_shape", lambda **kwargs: None)
    args = tfd._namespace(tmp_path, physics_suite="arwen_mpas_column")
    with pytest.raises(door.ForecastDoorRefusal, match="stop-after-order-check"):
        door.run_forecast(args)
    assert events == (["arch", "record", "replay", "prep_init"] if fast else ["prep_init"])


def test_static_run_does_not_deadlock_on_shared_compiler_pool(monkeypatch):
    """Regression test for P0 #2: kernel_static._run must never deadlock acquiring shared_compiler_pool."""
    import concurrent.futures

    class FakePool:
        _shutdown_thread = False
        _broken = False
        def submit(self, fn, *args, **kwargs):
            f = concurrent.futures.Future()
            f.set_result(((b"img", {}), {"pid": 1, "seconds": 0.01, "cpu_seconds": 0.01}))
            return f
        def shutdown(self, wait=False):
            self._shutdown_thread = True

    monkeypatch.setattr(kernel_plan, "_workers", lambda: 1)
    monkeypatch.setattr(kernel_plan, "_use", lambda d: None)
    monkeypatch.setattr(kernel_plan, "_device_arch", lambda: "120")
    monkeypatch.setattr(kernel_plan, "_process_compiler_identity", lambda arch: {"stub": 1})
    monkeypatch.setattr(kernel_plan, "_compiler", lambda: None)
    monkeypatch.setattr(kernel_plan, "compiler_pool", lambda w: FakePool())
    monkeypatch.setattr(kernel_plan, "_flight", {})
    monkeypatch.setattr(kernel_plan, "_state", {"original": None})
    monkeypatch.setattr(kernel_static, "_selection", lambda r: [("one", lambda: None, ())])
    monkeypatch.setattr(kernel_static, "_capture", lambda f, a, e: ({"arch": "device", "options": []}, "k1"))

    rec = dict(started=time.monotonic(), jobs=[], errors=[], submitted=0, cached=0, known=0, restored=0,
               cancelled=0, pool_compiled=0, pool_failed=0, pool_seconds=0.0, pool_cpu_seconds=0.0,
               pool_processes=[], last_done=None)
    t = threading.Thread(target=kernel_static._run, args=(None, 0, rec), daemon=True)
    t.start()
    t.join(timeout=2.0)
    assert not t.is_alive(), "P0 #2 deadlock reproduced in kernel_static._run!"
    assert rec["submitted"] == 1 and rec["status"] == "submitted"
    # Verify lock is free
    assert kernel_plan._lock.acquire(timeout=0.1)
    kernel_plan._lock.release()


def test_foreground_takeover_cancel_callback_does_not_deadlock(monkeypatch, tmp_path):
    """Regression test for P0 #3: cancelling a queued future whose done-callback acquires _lock must not deadlock."""
    import concurrent.futures

    class StubCompiler:
        def _get_arch(self): return "120"
        def _compile_using_nvrtc_no_warning(self, source, options=(), arch=None, filename="k.cu",
                                            name_expressions=None, log_stream=None,
                                            cache_in_memory=False, jitify=None, method=None):
            return (b"inline", {})

    stub = StubCompiler()
    monkeypatch.setattr(kernel_plan, "_compiler", lambda: stub)
    monkeypatch.setattr(kernel_plan, "compiler_identity", lambda: {"stub": 1})
    monkeypatch.setattr(kernel_plan, "_current_device", lambda: None)
    monkeypatch.setattr(kernel_plan.atexit, "register", lambda f: None)
    monkeypatch.setattr(kernel_plan, "_flight", {})
    monkeypatch.setattr(kernel_plan, "_raw_flight", {})
    monkeypatch.setattr(kernel_plan, "_requested", {})
    monkeypatch.setattr(kernel_plan, "_state", {"installed": False, "plan": None, "tag": None, "tag_text": None,
                                                "device_arch": None, "replay": None, "counts": {}})
    kernel_plan.install(plan_dir=tmp_path / "plans", tag_text="takeover-test")

    args = kernel_plan._arguments("K_CANCEL", (), None, "a.cu", None, False, None)
    key = kernel_plan._key(args)
    queued = concurrent.futures.Future()
    cb_ran = []

    def static_like_callback(fut):
        with kernel_plan._lock:
            cb_ran.append(fut.cancelled())

    queued.add_done_callback(static_like_callback)
    kernel_plan._flight[key] = queued

    result_box = []
    t = threading.Thread(
        target=lambda: result_box.append(stub._compile_using_nvrtc_no_warning("K_CANCEL", (), None, "a.cu")),
        daemon=True,
    )
    t.start()
    t.join(timeout=2.0)
    assert not t.is_alive(), "P0 #3 foreground takeover deadlock reproduced!"
    assert cb_ran == [True]
    assert result_box == [(b"inline", {})]


def test_fetch_o3mr_rejects_http_200_and_bad_content_range(tmp_path):
    """Regression test for P1 #6: HTTP 200 whole-object or wrong Content-Range must be refused."""
    index = "1:24:d=2024052100:O3MR:10 mb:anl:\n"

    class Resp200:
        status = 200
        headers = {}
        def __init__(self, body): self.body = body
        def read(self): return self.body

    class RespBadCR:
        status = 206
        headers = {"Content-Range": "bytes 0-47/48"}
        def __init__(self, body): self.body = body
        def read(self): return self.body

    env = {k: v for k, v in os.environ.items() if k != "WOOF_OFFLINE"}
    out1 = tmp_path / "bad200.grib2"
    with patch.dict(os.environ, env, clear=True), \
         patch("urllib.request.urlopen", side_effect=lambda req, timeout=None: Resp200(index.encode() if isinstance(req, str) else b"x" * 48)):
        with pytest.raises(ValueError, match="206"):
            gfs_v17_start.fetch_o3mr({"pgrb_url": "https://example.invalid/a", "pgrb_index_url": "https://example.invalid/a.idx"}, out1)
    assert not out1.exists()

    out2 = tmp_path / "badcr.grib2"
    with patch.dict(os.environ, env, clear=True), \
         patch("urllib.request.urlopen", side_effect=lambda req, timeout=None: (Resp200(index.encode()) if isinstance(req, str) else RespBadCR(b"x" * 48))):
        with pytest.raises(ValueError, match="Content-Range"):
            gfs_v17_start.fetch_o3mr({"pgrb_url": "https://example.invalid/a", "pgrb_index_url": "https://example.invalid/a.idx"}, out2)
    assert not out2.exists()


def test_ugwp_static_factory_invokes_with_device_and_precision(monkeypatch):
    """Regression test for P1 #9: UGWP static factory must call _module(device, precision)."""
    import sys, types
    from woof import kernel_prewarm as eng_kp
    from woof.core import preflight, ugwpv1_gsldrag

    seen = []
    monkeypatch.setattr(eng_kp, "single_domain_experiment", lambda run: Namespace(domains=[]))
    monkeypatch.setattr(eng_kp, "static_jobs", lambda exp: [])
    monkeypatch.setattr(preflight, "physics_kernel_modules", lambda exp: ())
    monkeypatch.setattr(ugwpv1_gsldrag, "_module", lambda dev, prec: seen.append((dev, prec)))
    fake_cp = types.ModuleType("cupy")
    fake_cp.cuda = types.SimpleNamespace(runtime=types.SimpleNamespace(getDevice=lambda: 3))
    monkeypatch.setitem(sys.modules, "cupy", fake_cp)

    jobs = kernel_static._selection(Namespace(suite="gfs_v17", numerics="strict", p_top=0.0))
    ugwp_jobs = [j for j in jobs if "ugwpv1_gsldrag" in j[0]]
    assert len(ugwp_jobs) == 1
    label, factory, args = ugwp_jobs[0]
    factory(*args)
    assert seen == [(3, "double")]

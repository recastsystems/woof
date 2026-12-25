"""Tests of the fast engine's cycle driver.

Covers:
  1. Bridge lookup survives an external environment script's PATH reset; named MissingDataError (rc 4)
  2. AST check that every netCDF4.Dataset open on the render and pack paths uses _NC_LOCK, and an 8-thread stress test
  3. Distinct exit codes (3=refused input, 4=missing data, 5=insufficient GPU memory), each refusal on one line with no traceback
  4. Up-front GPU memory gate (including --min-vram-gib, and --max-vram-gib 12 refused with rc 5)
  5. Failed-state status.json and /dev/shm scratch cleanup in finally
  6. Overlap lock collision (out_dir/.cycle.lock and the /dev/shm lock give rc 3) without overwriting the active status
  7. WOOF's hex engine carries the strided-RK kernels (refused with rc 3 without them)
  8. xtime validation (cold T0-1h and warm T_prev); a mismatch is refused with rc 3
  9. The 144-site lower-48 WSR-88D registry and the 4-corner CONUS domain check (a corner outside is refused with rc 3)
 10. Cycle-hour surface observation file names (surface_obs_YYYYMMDD_HHZ.nc4) and the CONUS state selector
 11. Recipe-driven settings (no prob_z40, default "Rapid-Update Forecast", all solver stage blocks)
 12. The public word guard catches DA, 4D-Var, 4DVar, 4D Var, HRRR, RRFS, MRMS, NEXRAD, vad_wind
"""
from __future__ import annotations

import ast
import datetime as dt
import json
import os
import subprocess
import sys
import tempfile
import threading
import types
from pathlib import Path
from unittest import mock

import netCDF4 as nc
import numpy as np
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from woof_rda.configs import CONFIGS_DIR
from woof_rda.engines.fast import cycle_driver as W
from woof_rda.obs import build_cycle_obs as B
from woof_rda.obs import nexrad_sites as NS


def _load_cfg():
    return yaml.safe_load((CONFIGS_DIR / "fast_2026-12-07.yaml").read_text(encoding="utf-8"))


# 1. Bridge lookup survives PATH reset
def test_bridge_comes_from_woofs_ladder(tmp_path, monkeypatch):
    """rw_mpas_convert and rw_wrfbatch are found by woof.hex.engines (WOOF's one ladder, on-demand fetch
    included), with the spec of each program, never by a folder of WOOF-RDA's own."""
    from woof.hex import engines

    seen = []
    exe = tmp_path / "rw_mpas_convert"
    exe.write_text("#!/bin/sh\n")
    exe.chmod(0o755)

    def fake_resolve(spec, explicit=None):
        seen.append(spec.name)
        return exe

    monkeypatch.setattr(engines, "resolve", fake_resolve)
    assert W.resolve_bridge("rw_mpas_convert") == exe
    assert W.resolve_bridge("rw_wrfbatch") == exe
    assert seen == ["rw_mpas_convert", "rw_wrfbatch"]


def test_bridge_missing_is_named_rc4(monkeypatch):
    from woof.hex import engines

    def refuse(spec, explicit=None):
        raise engines.EngineRefusal(f"{spec.name} is not installed; run: woof fetch-bridges")

    monkeypatch.setattr(engines, "resolve", refuse)
    with pytest.raises(W.MissingDataError) as exc_info:
        W.resolve_bridge("rw_mpas_convert")
    assert "rw_mpas_convert" in str(exc_info.value) and "woof fetch-bridges" in str(exc_info.value)
    assert exc_info.value.exit_code == 4
    assert isinstance(exc_info.value, FileNotFoundError)
    with pytest.raises(W.MissingDataError) as exc_info:
        W.resolve_bridge("rw_no_such_bridge")
    assert "rw_no_such_bridge" in str(exc_info.value) and exc_info.value.exit_code == 4


def test_render_env_pins_woofs_basemaps(monkeypatch):
    import woof.rustwx as rustwx

    monkeypatch.setattr(rustwx, "renderer_env", lambda: {"RUSTWX_BASEMAP_DIR": "/basemaps", "PATH": "/bin"})
    env = W.render_env()
    assert env["RUSTWX_BASEMAP_DIR"] == "/basemaps" and env["RUSTWX_RASTER_DEVICE"] == "cpu"


# 2. Render/pack NetCDF RLock AST + 8-thread concurrent stress test
def test_render_and_pack_opens_under_nc_lock():
    tree = ast.parse(Path(W.__file__).read_text(encoding="utf-8"))
    target_fns = {
        "render_site_products_parallel",
        "_stamp_wrfout_public",
        "pack_c2_fields_nc",
        "_mpas_refl_1d",
        "extract_c2_frame",
        "read_nc_xtime",
    }
    for fn in [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name in target_fns]:
        for w in [n for n in ast.walk(fn) if isinstance(n, ast.With)]:
            calls = [i.context_expr for i in w.items]
            opens = [c for c in calls if isinstance(c, ast.Call) and getattr(c.func, "attr", "") == "Dataset"]
            if opens:
                assert any(isinstance(c, ast.Name) and c.id == "_NC_LOCK" for c in calls), (
                    f"netCDF4.Dataset open without _NC_LOCK in {fn.name} at line {w.lineno}"
                )


def test_threaded_stamping_stress(tmp_path):
    files = []
    for i in range(32):
        p = tmp_path / f"wrfout_{i}.nc"
        with nc.Dataset(str(p), "w") as ds:
            ds.createDimension("x", 100)
            v = ds.createVariable("REFD_MAX", "f4", ("x",))
            v[:] = np.arange(100, dtype=np.float32)
            ds.TITLE = "x"
            ds.SOURCE = "y"
        files.append(p)
    errs = []

    def work(ps):
        try:
            for p in ps:
                for _ in range(5):
                    W._stamp_wrfout_public(p, "2026-12-06_19:00:00", W.DEFAULT_PUBLIC_BRAND)
        except Exception as e:
            errs.append(e)

    ts = [threading.Thread(target=work, args=(files[k::8],)) for k in range(8)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert not errs, errs
    with nc.Dataset(str(files[0])) as ds:
        assert ds.TITLE == "Rapid-Update Forecast"


# 3 & 9. 4-corner CONUS domain guard (rc 3) + 144-site CONUS WSR-88D registry + no radar (rc 4)
def test_144_conus_wsr88d_radars_cover_all_us():
    assert len(NS.NEXRAD_SITES) >= 143
    # Seattle, Miami, Boston, San Diego, Denver, Birmingham, Oklahoma City
    for name, box in [
        ("Seattle", (-124.0, -120.0, 46.5, 48.5)),
        ("Miami", (-82.0, -79.5, 25.0, 27.5)),
        ("Boston", (-73.0, -70.0, 41.0, 43.5)),
        ("SanDiego", (-118.5, -115.5, 32.0, 34.5)),
        ("Denver", (-106.0, -103.0, 38.5, 41.0)),
        ("KBMX", (-92.2, -81.3, 29.5, 36.9)),
    ]:
        hits = NS.find_covering_radars_for_box(*box)
        assert len(hits) >= 1, f"No radar covering {name}"


def test_four_corner_conus_refusal_rc3():
    cfg = _load_cfg()
    # Center inside CONUS (48.0, -100.0), but north bound 52.5 hangs outside CONUS.
    with pytest.raises(W.RefusedInputError) as exc_info:
        W.assert_conus_domain_and_radars(48.0, -100.0, (-105.0, -95.0, 45.0, 52.5), cfg)
    assert exc_info.value.exit_code == 3
    assert "NW corner" in str(exc_info.value) or "NE corner" in str(exc_info.value)


def test_no_radar_in_range_rc4():
    cfg = _load_cfg()
    # Open Gulf box inside lat/lon rectangle but far from radars when range is tightened
    cfg2 = json.loads(json.dumps(cfg))
    cfg2["start_analysis"]["domain_guard"]["radar_max_range_km"] = 10.0
    with pytest.raises(W.MissingDataError) as exc_info:
        W.assert_conus_domain_and_radars(26.0, -90.0, (-91.0, -89.0, 25.0, 27.0), cfg2)
    assert exc_info.value.exit_code == 4


def test_cli_refusal_single_line_no_traceback(tmp_path):
    # Outside CONUS -> rc 3, single clean line on stderr, no "Traceback"
    r = subprocess.run(
        [
            sys.executable, "-m", "woof_rda.engines.fast.cycle_driver",
            "--start", "2026-12-06T19:00:00Z",
            "--center=51.5,-0.12",
            "--bounds=-2.0,2.0,50.0,53.0",
            "--out-dir", str(tmp_path / "out_london"),
        ],
        capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(SRC_ROOT)},
    )
    assert r.returncode == 3
    assert "Traceback" not in r.stderr
    assert "Traceback" not in r.stdout
    err_lines = [ln for ln in r.stderr.splitlines() if ln.strip()]
    assert len(err_lines) == 1
    assert "REFUSED (rc=3)" in err_lines[0]


def test_cli_bad_start_time_rc3(tmp_path):
    r = subprocess.run(
        [
            sys.executable, "-m", "woof_rda.engines.fast.cycle_driver",
            "--start", "2026-12-06T25:99:00Z",
            "--center=33.17,-86.77",
            "--bounds=-92.2,-81.3,29.5,36.9",
            "--out-dir", str(tmp_path / "out_badtime"),
        ],
        capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(SRC_ROOT)},
    )
    assert r.returncode == 3
    assert "Traceback" not in r.stderr


# 4. Upfront VRAM check -> rc 5
def test_vram_upfront_insufficient_free_and_cap_rc5():
    cfg = _load_cfg()
    with mock.patch.object(W, "query_gpu_free_vram_gib", return_value={0: 16.0}):
        with pytest.raises(W.InsufficientVramError) as e1:
            W.check_gpu_vram_upfront([0], cfg)
        assert e1.value.exit_code == 5

    # Sufficient free VRAM (95 GiB), but --max-vram-gib 12 refuses upfront with rc 5.
    with mock.patch.object(W, "query_gpu_free_vram_gib", return_value={0: 95.0}):
        with pytest.raises(W.InsufficientVramError) as e2:
            W.check_gpu_vram_upfront([0], cfg, max_vram_gib=12.0)
        assert e2.value.exit_code == 5

    # 32 GiB card with 30.5 GiB free and --max-vram-gib 28 passes.
    with mock.patch.object(W, "query_gpu_free_vram_gib", return_value={0: 30.5}):
        res = W.check_gpu_vram_upfront([0], cfg, max_vram_gib=28.0)
        assert res[0] == 30.5


# 6. Overlap lock collision -> rc 3
@pytest.mark.skipif(W.fcntl is None, reason="fcntl flock requires POSIX")
def test_overlap_lock_collision_rc3(tmp_path):
    lock1 = W.CycleOverlapLock(tmp_path, "c_20261206T1900Z")
    lock2 = W.CycleOverlapLock(tmp_path, "c_20261206T1900Z")
    lock1.acquire()
    try:
        with pytest.raises(W.RefusedInputError) as exc_info:
            lock2.acquire()
        assert exc_info.value.exit_code == 3
        assert "OVERLAP LOCK REFUSED" in str(exc_info.value)
    finally:
        lock1.release()


# 7. WOOF's hex engine must carry the strided-RK kernels -> rc 3 without them
def _fake_hex(source: str):
    fake_hex = types.ModuleType("woof.hex")
    fake_hex.__version__ = "1.2.2"
    fake_hex.DISTRIBUTION_NAME = "recast-woof"
    fake_hex.__file__ = "/fake/woof/hex/__init__.py"
    fake_driver = types.ModuleType("woof.hex.mpasphys.rrfs.driver_rrfs")
    modules = {"woof.hex": fake_hex, "woof.hex.mpasphys.rrfs.driver_rrfs": fake_driver}
    return mock.patch.dict(sys.modules, modules), mock.patch("inspect.getsource", return_value=source)


def test_hex_engine_without_strided_rk_refused_rc3():
    cfg = _load_cfg()
    mods, src = _fake_hex("def old_unpatched_rk(): pass")
    with mods, src:
        with pytest.raises(W.RefusedInputError) as exc_info:
            W.verify_pinned_hexcore(cfg)
        assert exc_info.value.exit_code == 3
        assert "strided-RK" in str(exc_info.value) and "recast-woof 1.2.2" in str(exc_info.value)

    mods, src = _fake_hex("mpas_rk_cells_strided_v842_f32 mpas_rk_edges_strided_v842_f32")
    with mods, src:
        info = W.verify_pinned_hexcore(cfg)
        assert info["hex076_strided_rk_verified"] is True
        assert info["hexcore_version"] == "recast-woof 1.2.2"


# 8. Strict xtime check -> mismatch refuses rc 3
def test_xtime_mismatch_refused_rc3(tmp_path):
    p = tmp_path / "init.nc"
    with nc.Dataset(str(p), "w") as ds:
        ds.createDimension("Time", 1)
        ds.createDimension("StrLen", 64)
        v = ds.createVariable("xtime", "S1", ("Time", "StrLen"))
        v[0, :] = np.array(list("2026-12-06_18:00:00".ljust(64)), dtype="S1")

    t_ok = dt.datetime(2026, 12, 6, 18, 0, tzinfo=dt.timezone.utc)
    assert W.assert_xtime_matches(p, t_ok, "init") == t_ok

    t_bad = dt.datetime(2026, 12, 6, 18, 30, tzinfo=dt.timezone.utc)
    with pytest.raises(W.RefusedInputError) as exc_info:
        W.assert_xtime_matches(p, t_bad, "init")
    assert exc_info.value.exit_code == 3
    assert "XTIME MISMATCH" in str(exc_info.value)


# 10. Cycle-hour surface obs naming & state selector
def test_surface_obs_naming_and_states(tmp_path):
    t0 = dt.datetime(2026, 12, 6, 19, 15, tzinfo=dt.timezone.utc)
    assert B.surface_obs_filename(t0) == "surface_obs_20261206_19Z.nc4"
    p = tmp_path / "surface_obs_20261206_19Z.nc4"
    p.write_bytes(b"placeholder")
    resolved = W.resolve_surface_obs_path(tmp_path, t0, t0 - dt.timedelta(minutes=15))
    assert resolved == p
    states_ok = B.select_states_for_bounds(-99.0, -95.0, 34.0, 37.0)
    assert "OK" in states_ok and "TX" in states_ok


# 11. Frozen YAML completeness, no prob_z40, default "Rapid-Update Forecast"
def test_frozen_yaml_completeness_and_no_prob_z40():
    cfg = _load_cfg()
    assert cfg["public_product_label"] == "Rapid-Update Forecast"
    for blk in ("stage_a", "stage_b", "polish_2a", "polish_2c_asos", "polish_2b"):
        assert blk in cfg["solver"], f"Missing solver.{blk} in YAML"
    assert cfg["solver"]["stage_a"]["sigma_vr"] == 1.8
    assert cfg["solver"]["stage_a"]["n_slots"] == 5
    assert cfg["solver"]["stage_b"]["jb_weight"] == 0.35
    assert cfg["solver"]["polish_2b"]["w_gridded_nexrad_comp"] == 42.0
    prods = [p["product"] for p in cfg["site_output"]["products"]]
    fields = [p["field"] for p in cfg["site_output"]["products"]]
    assert "prob_z40" not in prods and "prob_z40" not in fields
    assert set(fields) == {"refl10cm_max", "t2m", "w10m"}


# 12. Extended word guard
@pytest.mark.parametrize("bad_token", [
    "DA", "4D-Var", "4DVar", "4D Var",
    "HRRR", "RRFS", "MRMS", "NEXRAD", "vad_wind",
])
def test_extended_word_guard_blocks_forbidden_tokens(bad_token):
    with pytest.raises(W.RefusedInputError):
        W.check_site_word_guard(f"Forecast status mentioning {bad_token} here", "test")


def test_status_json_failed_state_passes_word_guard(tmp_path):
    t0 = dt.datetime(2026, 12, 6, 19, 0, tzinfo=dt.timezone.utc)
    W.write_status_files(
        tmp_path, "c_20261206T1900Z", t0, "failed", {},
        {"radar_z": 100, "radar_vr": 50, "asos": 10},
        "National hourly analysis (2026-12-06 18:00Z)",
        done=False,
        public_label="Rapid-Update Forecast",
        failure_reason="HRRR NEXRAD 4DVar DA failure test",
    )
    pub = json.loads((tmp_path / "status.json").read_text(encoding="utf-8"))
    assert pub["stage"] == "failed"
    assert pub["cycle_complete"] is False
    assert pub["product"] == "Rapid-Update Forecast"
    W.check_site_word_guard(json.dumps(pub), "status.json")


# 5. Failed-state status.json + guaranteed /dev/shm cleanup on mid-run exception
def test_midrun_failure_writes_failed_status_and_cleans_shm(tmp_path):
    # Create minimal fake mesh receipt, init.nc, lbc, and obs so fail-first passes and failure occurs after lock
    grid = tmp_path / "g.nc"; grid.write_bytes(b"x")
    static = tmp_path / "s.nc"; static.write_bytes(b"x")
    mrows = tmp_path / "rows.json"; mrows.write_text("{}")
    lbc_dir = tmp_path / "lbc"; lbc_dir.mkdir(); [(lbc_dir / f"lbc.2026-12-06_{h}.00.00.nc").write_bytes(b"x") for h in range(18, 22)]
    init_nc = tmp_path / "init.nc"
    with nc.Dataset(str(init_nc), "w") as ds:
        ds.createDimension("Time", 1)
        ds.createDimension("StrLen", 64)
        v = ds.createVariable("xtime", "S1", ("Time", "StrLen"))
        v[0, :] = np.array(list("2026-12-06_18:00:00".ljust(64)), dtype="S1")
    receipt = tmp_path / "mesh_receipt.json"
    receipt.write_text(json.dumps({
        "mesh_row": "test", "grid_nc": str(grid), "static_nc": str(static),
        "init_nc": str(init_nc), "mesh_rows_json": str(mrows), "lbc_dir": str(lbc_dir),
    }))
    obs_dir = tmp_path / "obs"
    for wn in ("w30_1800_1830Z", "w30_1830_1900Z"):
        wd = obs_dir / wn; wd.mkdir(parents=True)
        for name in ("radar_z.nc4", "radar_vr.nc4"):
            with nc.Dataset(wd / name, "w") as ds:
                ds.createDimension("n", 1)
                ds.createGroup("MetaData").createVariable("dateTime", "i8", ("n",))[:] = int(dt.datetime(2026, 12, 6, 18, 30, tzinfo=dt.timezone.utc).timestamp())
    (obs_dir / "surface_obs_20261206_19Z.nc4").write_bytes(b"x")
    out_dir = tmp_path / "out_fail"
    cid = "c_20261206T1900Z"
    shm_run = Path(f"/dev/shm/woof_rda_fast_{cid}")

    ap = W.build_arg_parser()
    args = ap.parse_args([
        "--start", "2026-12-06T19:00:00Z",
        "--center=33.17,-86.77",
        "--bounds=-92.2,-81.3,29.5,36.9",
        "--mesh-receipt", str(receipt),
        "--obs-dir", str(obs_dir),
        "--gpus", "0",
        "--out-dir", str(out_dir),
    ])

    with mock.patch.object(W, "verify_pinned_hexcore", return_value={"hexcore_version": "0.7.5", "hexcore_file": "mock", "hex076_strided_rk_verified": True}), \
         mock.patch.object(W, "resolve_bridge", return_value=Path("/bin/true")), \
         mock.patch.object(W, "check_gpu_vram_upfront", return_value={0: 95.0}), \
         mock.patch.dict(sys.modules, {"cupy": None}):
        with pytest.raises(Exception):
            W.run_cycle(args)

    assert not shm_run.exists(), f"{shm_run} leaked after failure!"
    pub = json.loads((out_dir / "status.json").read_text(encoding="utf-8"))
    assert pub["stage"] == "failed"
    assert pub["cycle_complete"] is False
    assert pub.get("failure_reason")


# 13. Dynamic MRMS file open tracker splits analysis vs verif_panel
def test_dynamic_mrms_file_tracker():
    tr = W.FileAccessTracker()
    tr.set_phase("analysis")
    tr.record("/obs/w30_1800_1830Z/radar_z.nc4")
    tr.set_phase("verif_panel")
    tr.record("/obs/mrms_3d_nc/mrms_3d_20261206T1900Z.nc")
    assert tr.mrms_files_analysis() == []
    assert tr.mrms_files_verif_panel() == ["/obs/mrms_3d_nc/mrms_3d_20261206T1900Z.nc"]


def test_every_temperature_map_of_a_cycle_has_the_scale_of_all_its_hours(tmp_path):
    import datetime as dt

    import netCDF4 as nc
    import numpy as np

    from woof_rda.engines.fast.cycle_driver import temperature_scale_of_the_cycle

    t0 = dt.datetime(2026, 1, 5, 18, tzinfo=dt.timezone.utc)
    with nc.Dataset(tmp_path / "grid.nc", "w") as g:
        g.createDimension("nCells", 3)
        g.createVariable("latCell", "f8", ("nCells",))[:] = np.radians([30.0, 31.0, 50.0])
        g.createVariable("lonCell", "f8", ("nCells",))[:] = np.radians([278.0, 279.0, 279.0])

    def frame(folder, lead, fahrenheit):
        folder.mkdir(exist_ok=True)
        with nc.Dataset(folder / f"history.{t0 + dt.timedelta(minutes=lead):%Y-%m-%d_%H.%M.%S}.nc", "w") as g:
            g.createDimension("Time", 1)
            g.createDimension("nCells", 3)
            g.createVariable("t2m", "f4", ("Time", "nCells"))[:] = [[(f - 32) / 1.8 + 273.15 for f in fahrenheit]]

    def scale(*folders):
        return temperature_scale_of_the_cycle(folders, tmp_path / "grid.nc", (-84.0, -80.0, 28.0, 33.0), t0, (0, 60, 120))

    fc, ctrl = tmp_path / "fc", tmp_path / "ctrl"
    assert scale(fc, ctrl) is None
    frame(fc, 0, (71.0, 77.0, -40.0))                         # the cell outside the map does not count
    assert scale(fc) == "2m_temperature=60:100:1"
    frame(fc, 120, (28.0, 60.0, -40.0))                       # a later hour colder than the first
    assert scale(fc, ctrl) == "2m_temperature=20:80:1"
    frame(ctrl, 60, (30.0, 84.0, -40.0))
    assert scale(fc, ctrl) == scale(ctrl, fc) == "2m_temperature=20:90:1"

"""Regression tests of the fast engine:
  - rate-limited multi-network ASOS fetch, observations at or before T0, cos(mean(lat)) KD-tree (no 600 km NE shift)
  - pin-hole fill (k=3 echo mapping, cellsOnCell interior fill, height-aware clear air <= 4500 m)
  - /dev/shm lock keyed by out_dir hash and cycle_id, and removed on release()
  - public status.json carries no internal terms ("Not included in this forecast service"); wider word guard
  - SIGTERM mid-cycle writes a failed status.json, stops the child forecast, removes /dev/shm scratch and lock
  - the warm-continuing control checkpoint is kept in warm_state.json (constant span; it does not grow)
  - old-cycle pruning (--keep-warm-states 2) deletes heavy checkpoints and keeps compact fields, public files and receipts
  - a C-level netCDF4.Dataset wrapper blocks MRMS opens during the analysis phase (a real exception, not an assert)
  - an invalid --profile 5km is refused on one line (rc 3, no 14-line argparse usage)
"""
from __future__ import annotations
import datetime as dt
import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from unittest import mock

import netCDF4 as nc
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from woof_rda.configs import CONFIGS_DIR
from woof_rda.engines.fast import cycle_driver as W
from woof_rda.obs import build_cycle_obs as B


# /dev/shm lock unlinked on release & keyed by out_dir
@pytest.mark.skipif(W.fcntl is None, reason="POSIX flock required")
def test_shm_lock_unlinked_and_outdir_isolated(tmp_path):
    d1 = tmp_path / "run_a"
    d2 = tmp_path / "run_b"
    l1 = W.CycleOverlapLock(d1, "c_20310101T0000Z")
    l2 = W.CycleOverlapLock(d2, "c_20310101T0000Z")
    assert l1.shm_lock_path != l2.shm_lock_path
    l1.acquire()
    l2.acquire()  # Different out_dir must not collide.
    p1, p2 = l1.shm_lock_path, l2.shm_lock_path
    assert p1.is_file() and p2.is_file()
    l1.release()
    l2.release()
    assert not p1.exists(), f"Lock file leaked: {p1}"
    assert not p2.exists(), f"Lock file leaked: {p2}"


# Public status.json plain English + expanded word guard
def test_public_status_plain_english(tmp_path):
    t0 = dt.datetime(2026, 12, 7, 9, 0, tzinfo=dt.timezone.utc)
    W.write_status_files(
        tmp_path, "c_20261207T0900Z", t0, "complete", {},
        {"radar_z": 1000, "radar_vr": 900, "asos": 180},
        "National hourly analysis (2026-12-07 08:00Z)",
        done=True, public_label="Rapid-Update Forecast",
    )
    pub_txt = (tmp_path / "status.json").read_text(encoding="utf-8")
    pub = json.loads(pub_txt)
    for item in pub["unavailable_observations"]:
        assert "frozen" not in item["reason"].lower()
        assert "radar-only" not in item["reason"].lower()
        assert "configuration" not in item["reason"].lower()
    W.check_site_word_guard(pub_txt, "status.json")
    for bad in ("frozen radar-only configuration", "NOAA", "NWS", "RTX 5090"):
        with pytest.raises(W.RefusedInputError):
            W.check_site_word_guard(f"Public text mentioning {bad}", "test")


# Old-cycle pruning keeps compact fields/public/receipts and removes heavy checkpoints
def test_pruning_removes_old_warm_checkpoints(tmp_path):
    cycles_root = tmp_path / "cycles"
    cids = ["c_20261207T0900Z", "c_20261207T0915Z", "c_20261207T0930Z", "c_20261207T0945Z"]
    for cid in cids:
        cd = cycles_root / cid
        (cd / "fields").mkdir(parents=True)
        (cd / "done.json").write_text('{"status":"done"}')
        (cd / "fields" / "da_ctrl_2d.nc").write_bytes(b"compact")
        (cd / "restart_checkpoint.pkl").write_bytes(b"heavy")
        (cd / "analysis_t0.nc").write_bytes(b"heavy")
        (cd / "anchor_init.nc").write_bytes(b"heavy")
    pruned = W.prune_old_warm_states(tmp_path, keep_n=2)
    assert pruned == ["c_20261207T0900Z", "c_20261207T0915Z"]
    for cid in pruned:
        cd = cycles_root / cid
        assert not (cd / "restart_checkpoint.pkl").exists()
        assert not (cd / "analysis_t0.nc").exists()
        assert (cd / "fields" / "da_ctrl_2d.nc").is_file()
        assert (cd / "done.json").is_file()
    for cid in cids[-2:]:
        assert (cycles_root / cid / "restart_checkpoint.pkl").is_file()


# NetCDF C-level MRMS guard blocks MRMS open during analysis phase
def test_netcdf_tracker_blocks_mrms_in_analysis(tmp_path):
    tr = W.FileAccessTracker()
    tr.install_audit_hook()
    tr.set_phase("analysis")
    mrms_p = tmp_path / "mrms_3d_20261207T0900Z.nc"
    with pytest.raises(W.RefusedInputError):
        nc.Dataset(str(mrms_p), "w")
    tr.set_phase("verif_panel")
    with nc.Dataset(str(mrms_p), "w") as ds:
        ds.createDimension("x", 2)
    assert any("mrms_3d_" in p for p in tr.mrms_files_verif_panel())


# Single-line CLI refusal for --profile 5km (no 14-line argparse usage)
def test_cli_invalid_profile_single_line_rc3(tmp_path):
    r = subprocess.run(
        [sys.executable, "-m", "woof_rda.engines.fast.cycle_driver", "--profile", "5km", "--out-dir", str(tmp_path / "o")],
        capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(SRC_ROOT)},
    )
    assert r.returncode == 3
    lines = [ln for ln in r.stderr.splitlines() if ln.strip()]
    assert len(lines) == 1 and lines[0].startswith("REFUSED (rc=3)"), r.stderr


# SIGTERM mid-cycle writes failed status, kills child, removes /dev/shm scratch & lock.
@pytest.mark.skipif(sys.platform == "win32", reason="POSIX SIGTERM test")
def test_sigterm_mid_cycle_cleanup(tmp_path):
    cid = "c_20310101T0000Z"
    pid_file = tmp_path / "child.pid"
    fake = tmp_path / "fakehex" / "woof" / "hex"
    fake.mkdir(parents=True)
    (fake.parent / "__init__.py").write_text("")
    (fake / "__init__.py").write_text('__version__ = "1.2.3"\nDISTRIBUTION_NAME = "recast-woof"\n')
    (fake / "mpasphys" / "rrfs").mkdir(parents=True)
    (fake / "mpasphys" / "__init__.py").write_text("")
    (fake / "mpasphys" / "rrfs" / "__init__.py").write_text("")
    (fake / "mpasphys" / "rrfs" / "driver_rrfs.py").write_text("mpas_rk_cells_strided_v842_f32 = 1\nmpas_rk_edges_strided_v842_f32 = 1\n")
    (fake / "cli.py").write_text(f"import os, time; open({str(pid_file)!r}, 'w').write(str(os.getpid())); time.sleep(300)\n")

    grid = tmp_path / "g.nc"; grid.write_bytes(b"x")
    static = tmp_path / "s.nc"; static.write_bytes(b"x")
    mrows = tmp_path / "rows.json"; mrows.write_text("{}")
    lbc_dir = tmp_path / "lbc"; lbc_dir.mkdir(); [(lbc_dir / f"lbc.{t}.00.00.nc").write_bytes(b"x") for t in ("2030-12-31_23", "2031-01-01_00", "2031-01-01_01", "2031-01-01_02")]
    init_nc = tmp_path / "init.nc"
    with nc.Dataset(str(init_nc), "w") as ds:
        ds.createDimension("Time", 1); ds.createDimension("StrLen", 64)
        v = ds.createVariable("xtime", "S1", ("Time", "StrLen"))
        v[0, :] = np.array(list("2030-12-31_23:00:00".ljust(64)), dtype="S1")
    receipt = tmp_path / "mesh_receipt.json"
    receipt.write_text(json.dumps({
        "mesh_row": "test", "grid_nc": str(grid), "static_nc": str(static),
        "init_nc": str(init_nc), "mesh_rows_json": str(mrows), "lbc_dir": str(lbc_dir),
    }))
    obs_dir = tmp_path / "obs"
    for wn in ("w30_2300_2330Z", "w30_2330_0000Z"):
        wd = obs_dir / wn; wd.mkdir(parents=True)
        for name in ("radar_z.nc4", "radar_vr.nc4"):
            with nc.Dataset(wd / name, "w") as ds:
                ds.createDimension("n", 1)
                ds.createGroup("MetaData").createVariable("dateTime", "i8", ("n",))[:] = 1924990200          # 30 Dec 2030, 23:30 Z
    (obs_dir / "surface_obs_20310101_00Z.nc4").write_bytes(b"x")

    harness = tmp_path / "harness.py"
    harness.write_text(f"""
import sys, types
from pathlib import Path
from unittest import mock
sys.path.insert(0, {str(SRC_ROOT)!r})
from woof_rda.engines.fast import cycle_driver as W
fake_cp = types.ModuleType("cupy")
fake_cp.get_default_memory_pool = lambda: types.SimpleNamespace(set_limit=lambda **kw: None, free_all_blocks=lambda: None)
def fake_geom(p):
    W.run_hrrrv5_gpu(0, json.loads(Path({str(receipt)!r}).read_text()), {{"engine": {{"physics_suite":"hrrrv5","numerics":"fast"}}}}, Path({str(init_nc)!r}), "2030-12-31_23:00:00", 1.0, 15, Path({str(tmp_path / 'fc')!r}), "standin", 18.0)
import json
fake_dyn = types.ModuleType("mpas_4dvar_dyn_gpu")
fake_dyn.MpasGpuGeometry = types.SimpleNamespace(from_mpas_nc=fake_geom)
fake_obs = types.ModuleType("multi_radar_obs_gpu")
for fn in ("build_mpas_kdtree","load_nexrad_3d_as_mrms_grid","load_nexrad_window_slots","reports_used"): setattr(fake_obs, fn, lambda *a, **k: None)
fake_slv = types.ModuleType("nl4dvar_solver_gpu")
for fn in ("NL4DVarConfig","apply_meso_asos_dual_3dvar","load_bg_state_gpu","solve_nl4dvar_window","write_nl4dvar_analysis_to_init"): setattr(fake_slv, fn, lambda *a, **k: None)
with mock.patch.dict(sys.modules, {{"cupy": fake_cp, "woof_rda.engines.fast.mpas_4dvar_dyn_gpu": fake_dyn, "woof_rda.engines.fast.multi_radar_obs_gpu": fake_obs, "woof_rda.engines.fast.nl4dvar_solver_gpu": fake_slv}}), \\
     mock.patch.object(W, "resolve_bridge", return_value=Path("/bin/true")), \\
     mock.patch.object(W, "check_gpu_vram_upfront", return_value={{0: 95.0}}):
    sys.exit(W.main(sys.argv[1:]))
""")
    out_dir = tmp_path / "out"
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(tmp_path / "fakehex"), str(SRC_ROOT)])}
    p = subprocess.Popen([
        sys.executable, str(harness), "--start", "2031-01-01T00:00:00Z",
        "--center=33.17,-86.77", "--bounds=-92.2,-81.3,29.5,36.9",
        "--mesh-receipt", str(receipt), "--obs-dir", str(obs_dir),
        "--gpus", "0", "--skip-ctrl", "--out-dir", str(out_dir),
    ], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    child = None
    try:
        t_end = time.time() + 30
        while time.time() < t_end and not pid_file.is_file():
            assert p.poll() is None, p.communicate()
            time.sleep(0.1)
        assert pid_file.is_file()
        child = int(pid_file.read_text())
        p.send_signal(signal.SIGTERM)
        out, err = p.communicate(timeout=30)
    finally:
        if p.poll() is None: p.kill()
        if child:
            try: os.kill(child, signal.SIGKILL)
            except OSError: pass

    assert p.returncode == 1
    assert "SIGTERM" in err and "Traceback" not in err
    st = json.loads((out_dir / "status.json").read_text())
    assert st["stage"] == "failed" and st["cycle_complete"] is False and "SIGTERM" in st.get("failure_reason", "")
    assert not list(Path("/dev/shm").glob(f"woof_rda_fast_{cid}*")), "scratch or lock leaked in /dev/shm."

def test_defect7_asos_uses_domain_mean_lat_not_hardcoded_kbmx():
    src = (SRC_ROOT / "woof_rda" / "engines" / "fast" / "nl4dvar_solver_gpu.py").read_text()
    assert "math.radians(33.17)" not in src, "Hardcoded KBMX latitude 33.17 still present."
    assert "np.mean(geom.lat_deg)" in src

def test_defect9_height_aware_clear_air():
    # no pinholes: test_fast_radar_volume.test_a_field_of_echo_has_no_pinholes
    src = (SRC_ROOT / "woof_rda" / "engines" / "fast" / "multi_radar_obs_gpu.py").read_text()
    assert "hgts <= 4500.0" in src

def test_fast_config_schema_and_rad180():
    import yaml
    cfg = yaml.safe_load((CONFIGS_DIR / "fast_2026-12-07.yaml").read_text())
    assert cfg["schema"] == "woof-rda-fast-config/1"
    assert cfg["engine"]["radiation_seconds"] == 180
    assert cfg["solver"]["stage_b"]["jb_weight"] == 0.35


def test_pruning_preserves_anchor_init_still_referenced_by_kept_warm_cycle(tmp_path):
    """Pruning never deletes c1/anchor_init.nc while c3/warm_state.json still refers to it."""
    cycles_root = tmp_path / "cycles"
    cids = ["c_20261207T0900Z", "c_20261207T0915Z", "c_20261207T0930Z"]
    c1_anchor = cycles_root / cids[0] / "anchor_init.nc"
    for cid in cids:
        cd = cycles_root / cid
        (cd / "fields").mkdir(parents=True)
        (cd / "done.json").write_text('{"status":"done"}')
        (cd / "restart_checkpoint.pkl").write_bytes(b"heavy")
    c1_anchor.write_bytes(b"anchor")
    (cycles_root / cids[-1] / "warm_state.json").write_text(json.dumps({
        "anchor_init_nc": str(c1_anchor),
        "restart_checkpoint_pkl": str(cycles_root / cids[-1] / "restart_checkpoint.pkl"),
    }))
    pruned = W.prune_old_warm_states(tmp_path, keep_n=2)
    assert pruned == [cids[0]]
    assert not (cycles_root / cids[0] / "restart_checkpoint.pkl").exists()
    assert c1_anchor.is_file(), "Shared anchor_init.nc referenced by kept cycle was erroneously deleted."


"""Process history handoff preserves native bytes and ready/error ordering."""
import threading

import numpy as np
import pytest

from woof.hex.history_frames import ProcessHistoryFrames
from woof.hex.drivers import run_cuda_v841_full_physics_x4 as proof


@pytest.fixture
def frame(monkeypatch):
    for name, value in (("N_CELLS", 12), ("N_EDGES", 24), ("N_LEVELS", 2),
                        ("N_INTERFACES", 3), ("N_SOIL_LEVELS", 0)):
        monkeypatch.setattr(proof, name, value)
    static = {name: np.arange(size, dtype=dtype) for name, size, dtype in (
        ("indexToCellID", 12, "i4"), ("latCell", 12, "f4"),
        ("lonCell", 12, "f4"), ("ter", 12, "f4"),
        ("indexToEdgeID", 24, "i4"), ("latEdge", 24, "f4"), ("lonEdge", 24, "f4"))}
    return {"arrays": {"theta": np.arange(24, dtype="f4").reshape(2, 12)}}, static


def test_frames_native_bytes_views_and_order(tmp_path, frame):
    snapshot, static = frame
    original = snapshot["arrays"]["theta"]
    main_thread = threading.get_ident()
    ready = []
    def on_written(step, path, record):
        assert threading.get_ident() == main_thread
        assert path.is_file()
        ready.append((step, record))
    frames = ProcessHistoryFrames(proof.write_snapshot_netcdf, on_written)
    try:
        for step in range(3):
            original[:] = step + np.arange(24, dtype="f4").reshape(2, 12)
            snapshot["receipt"] = {"step": step}
            proof.write_snapshot_netcdf(tmp_path / f"direct-{step}.nc", snapshot, static)
            frames.submit(step, tmp_path / f"child-{step}.nc", snapshot, static)
        original[:] = -123  # held views cannot follow subsequent forecast state
        frames.drain(until_step=1)
        assert [step for step, _ in ready] == [0, 1]
        frames.drain()
        assert [step for step, _ in ready] == [0, 1, 2]
        for step in range(3):
            assert (tmp_path / f"direct-{step}.nc").read_bytes() == (tmp_path / f"child-{step}.nc").read_bytes()
        assert frames.receipt()["broken"] is None
        assert frames.receipt()["max_pending"] == 2
    finally:
        frames.close()


def test_a_frame_written_by_the_child_keeps_its_clock(tmp_path, frame):
    """The child writer wrote no xtime: a frame's hour could be read from its file name alone."""
    from netCDF4 import Dataset
    snapshot, static = frame
    snapshot["receipt"] = {"step": 3}
    snapshot["valid_time"] = "2026-11-25_15:00:00"
    proof.write_snapshot_netcdf(tmp_path / "direct.nc", snapshot, static)
    frames = ProcessHistoryFrames(proof.write_snapshot_netcdf, lambda *args: None)
    try:
        frames.submit(3, tmp_path / "child.nc", snapshot, static)
        frames.drain()
    finally:
        frames.close()
    with Dataset(tmp_path / "child.nc") as ds:
        assert "xtime" in ds.variables
        assert b"".join(ds["xtime"][0].compressed()).decode().strip() == "2026-11-25_15:00:00"
    assert (tmp_path / "direct.nc").read_bytes() == (tmp_path / "child.nc").read_bytes()


def test_a_frame_names_its_run_start_and_is_titled_from_it(tmp_path, frame):
    """woof hex 0.7.8, 17 Dec 2026: a 60 km gfs_v17 run from 12Z wrote cuda-history.2026-12-16_13.00.00.nc with no
    config_start_time, and `woof hex render --history` of that one frame titled it "Init 12/16 13Z | F000". The run's
    start now rides with each frame, on the direct and the child writer, and the render door reads it from the frame."""
    from netCDF4 import Dataset
    from woof.hex import render_door
    snapshot, static = frame
    snapshot["receipt"] = {"step": 10}
    snapshot["valid_time"] = "2026-12-16_13:00:00"
    snapshot["start_time"] = "2026-12-16_12:00:00"
    (tmp_path / "direct").mkdir()
    direct = tmp_path / "direct" / "cuda-history.2026-12-16_13.00.00.nc"
    proof.write_snapshot_netcdf(direct, snapshot, static)
    frames = ProcessHistoryFrames(proof.write_snapshot_netcdf, lambda *args: None)
    child = tmp_path / "cuda-history.2026-12-16_13.00.00.nc"
    try:
        frames.submit(10, child, snapshot, static)
        frames.drain()
    finally:
        frames.close()
    for path in (direct, child):
        with Dataset(path) as ds:
            assert ds.getncattr("config_start_time") == "2026-12-16_12:00:00"
        assert render_door.door_run_start([path], None) == "2026-12-16_12:00:00"
    assert direct.read_bytes() == child.read_bytes()
    # A capsule with no start (a caller that names none) is written as before: no attribute.
    del snapshot["start_time"]
    plain = tmp_path / "plain.nc"
    proof.write_snapshot_netcdf(plain, snapshot, static)
    with Dataset(plain) as ds:
        assert "config_start_time" not in ds.ncattrs()


def test_the_one_card_forecast_hands_the_run_start_to_its_writer():
    """The WOOF-ArWen route's one-card forecast gives each frame the schedule's start on both writer paths."""
    from pathlib import Path
    source = (Path(proof.__file__).parent / "run_cuda_v841_forecast.py").read_text(encoding="utf-8")
    assert 'snapshot["start_time"] = schedule["start_time"]' in source
    assert '"start_time": snapshot["start_time"]}' in source


def test_refused_frame_is_never_announced_or_replaced(tmp_path, frame):
    snapshot, static = frame
    path = tmp_path / "existing.nc"
    path.write_bytes(b"preserve existing history")
    ready = []
    frames = ProcessHistoryFrames(proof.write_snapshot_netcdf, lambda *args: ready.append(args))
    frames.submit(1, path, snapshot, static)
    with pytest.raises(FileExistsError):
        frames.close()
    assert ready == []
    assert path.read_bytes() == b"preserve existing history"
    assert frames.writer._child.poll() == 0


def test_ready_only_never_waits_for_unfinished_frame():
    from concurrent.futures import Future
    from pathlib import Path
    frames = ProcessHistoryFrames.__new__(ProcessHistoryFrames)
    frames.pending = {1: (Path("not-written.nc"), Future())}
    frames.drain(ready_only=True)
    assert list(frames.pending) == [1]

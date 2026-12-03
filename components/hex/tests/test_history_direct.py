"""How history bytes reach the disk (woof.hex.history_direct): through gpuwm_direct by default, behind or from an image.

Every route must publish the writer's own bytes; the failure cases (no room for the image, a full disk, a writer
killed mid-frame) publish nothing, give the memory back and say so plainly."""
from __future__ import annotations

import errno
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
import uuid

import numpy as np
import pytest

from woof.hex import history_direct, history_writer

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="sync_file_range and O_DIRECT are Linux")


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture
def image_dir(monkeypatch):
    """A folder of the image route's own in /dev/shm (another file system than tmp_path)."""
    if not Path("/dev/shm").is_dir():
        pytest.skip("no /dev/shm on this host")
    folder = Path("/dev/shm") / f"hex-direct-test-{uuid.uuid4().hex[:8]}"
    folder.mkdir()
    monkeypatch.setenv(history_direct.IMAGE_DIR_ENVIRONMENT, str(folder))
    monkeypatch.setattr(history_direct, "_last_image_bytes", 0)
    try:
        yield folder
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def _netcdf_writer(seed: int = 5, cells: int = 200_000, levels: int = 12):
    """A small chunked, deflated netCDF-4 file as HDF5 writes it (several variables, attributes, a clock)."""
    from netCDF4 import Dataset
    rng = np.random.default_rng(seed)
    fields = {f"v{k}": rng.standard_normal((1, cells, levels)).astype(np.float32).round(2) for k in range(6)}

    def write(path):
        assert not Path(path).exists()
        with Dataset(path, "w", format="NETCDF4_CLASSIC") as data:
            data.createDimension("Time", 1)
            data.createDimension("nCells", cells)
            data.createDimension("nVertLevels", levels)
            data.setncattr("schema", "test")
            for name, values in fields.items():
                variable = data.createVariable(name, "f4", ("Time", "nCells", "nVertLevels"), zlib=True, complevel=1)
                variable.setncattr("units", "1")
                variable[:] = values
                data.sync()
        return {"path": str(path), "bytes": Path(path).stat().st_size}
    return write


def test_a_process_without_the_driver_writes_behind_the_writer(tmp_path, monkeypatch):
    """Fails on 6ef265d6c: the frame's bytes were left to the page cache with a whole-file fdatasync every 1 GiB.
    Here the default route (direct) meets a process whose HDF5 has no driver, and writes behind."""
    monkeypatch.delenv(history_direct.DIRECT_ENVIRONMENT, raising=False)
    monkeypatch.setenv(history_direct.BEHIND_ENVIRONMENT, "1")
    target = tmp_path / "frame.nc"

    def write(path):
        with open(path, "wb") as stream:
            for k in range(8):
                stream.write(bytes([k]) * (1 << 20))
                stream.flush()
                time.sleep(0.08)
        return {"path": str(path), "bytes": 8 << 20}

    timings = {}
    record = history_writer.atomic_write(write, target, timings=timings)
    assert timings["direct_route"] == "behind"
    behind = timings["behind"]
    assert behind["route"] == "behind" and behind["errors"] == []
    assert behind["started_bytes"] == 8 << 20        # every byte had its writeback started before the fsync
    # How much the thread drops while the writer runs depends on when it is scheduled (0 on a loaded host); the drop
    # rule itself is held exactly by test_the_write_behind_drops_every_range_two_windows_behind.
    assert "rolling_flushes" not in timings
    assert record["path"] == str(target)
    assert target.read_bytes() == b"".join(bytes([k]) * (1 << 20) for k in range(8))


def test_the_write_behind_drops_every_range_two_windows_behind(tmp_path):
    """The drop rule, without the thread's timing: on an 8 MiB file with a 1 MiB window, one pass starts the
    writeback of all 8 windows and gives back every range more than two windows behind (6 MiB); the final pass at
    stop() starts the rest and drops nothing it has not waited for. (The threaded test above read 0 dropped bytes on
    a host at load, 27 Nov 2026: its count depended on scheduling, not on this rule.)"""
    if not history_direct.behind_available():
        pytest.skip("this system has no sync_file_range")
    target = tmp_path / "frame.nc"
    target.write_bytes(b"\0" * (8 << 20))
    behind = history_direct.WriteBehind(target, window=1 << 20, poll=3600.0)
    try:
        assert behind._open()
        behind._advance(target.stat().st_size, final=False)
        assert behind.started == 8 << 20
        assert behind.dropped == 6 << 20
        assert behind.errors == []
    finally:
        record = behind.stop()
    assert record["started_bytes"] == 8 << 20 and record["dropped_bytes"] == 6 << 20 and record["errors"] == []


def test_every_route_publishes_the_same_bytes(tmp_path, image_dir, monkeypatch):
    write = _netcdf_writer()
    hashes = {}
    for chosen in ("off", "behind", "image"):
        monkeypatch.setenv(history_direct.DIRECT_ENVIRONMENT, chosen)
        target = tmp_path / chosen / "cuda-history.2026-11-25_12.00.00.nc"
        target.parent.mkdir()
        timings = {}
        record = history_writer.atomic_write(write, target, timings=timings)
        assert timings["direct_route"] == chosen
        assert record["path"] == str(target) and record["bytes"] == target.stat().st_size
        assert history_writer.durable_marker(target).is_file()
        hashes[chosen] = _sha(target)
    assert hashes["off"] == hashes["behind"] == hashes["image"]
    image = timings["image"]
    assert image["bytes"] == (tmp_path / "image" / "cuda-history.2026-11-25_12.00.00.nc").stat().st_size
    assert not list(image_dir.iterdir())             # the image is gone once the copy is on the disk


def test_the_image_copy_is_exact_when_the_writer_goes_back(tmp_path, image_dir):
    """HDF5 rewrites its superblock and object headers at close, and may shorten the file: the copy follows."""
    image = image_dir / f"{history_direct.IMAGE_PREFIX}{os.getpid()}-x-frame.nc"
    destination = tmp_path / ".frame.tmp"
    rng = np.random.default_rng(1)
    body = rng.integers(0, 255, 90 * history_direct.MIB + 12_345, dtype=np.uint8).tobytes()
    copier = history_direct.ImageCopy(image, destination, threads=4, poll=0.01)
    with open(image, "wb") as stream:
        for start in range(0, len(body), 3 * history_direct.MIB):
            stream.write(body[start:start + 3 * history_direct.MIB])
            stream.flush()
            time.sleep(0.01)
        time.sleep(0.3)                               # let the follower copy most of it first
        for offset in (0, 17 * history_direct.MIB + 5, 40 * history_direct.MIB - 3):
            stream.seek(offset)
            stream.write(b"rewritten at close")
        stream.truncate(len(body) - 999)
    expected = image.read_bytes()
    stats = copier.finish()
    assert destination.read_bytes() == expected
    assert stats["copied_while_writing_bytes"] > 0 and stats["recopied_subblocks"] >= 3
    assert not image.exists()


def test_an_image_without_room_is_written_again_behind_with_one_line(tmp_path, image_dir, monkeypatch):
    monkeypatch.setenv(history_direct.DIRECT_ENVIRONMENT, "image")
    said = []
    monkeypatch.setattr(history_direct, "_say", said.append)
    monkeypatch.setattr(history_direct, "image_out_of_room", lambda error: True)
    target = tmp_path / "cuda-history.2026-11-25_12.00.00.nc"
    calls = []

    def write(path):
        calls.append(Path(path))
        Path(path).write_bytes(b"h" * 5000)
        if Path(path).parent == image_dir:
            raise RuntimeError("NetCDF: HDF error")
        return {"path": str(path), "bytes": 5000}

    timings = {}
    record = history_writer.atomic_write(write, target, timings=timings)
    assert [p.parent for p in calls] == [image_dir, tmp_path]
    assert target.read_bytes() == b"h" * 5000 and record["path"] == str(target)
    assert timings["direct_route"] == "behind" and "ran out of room" in timings["image_no_room"]
    assert len(said) == 1 and "writing it again on the behind route" in said[0] and "nothing was published" in said[0]
    assert not list(image_dir.iterdir()) and not list(tmp_path.glob(".*.tmp"))


def test_inside_an_encoder_session_the_caller_writes_it_again(tmp_path, image_dir, monkeypatch):
    """The encoder's chunks are consumed by the first try, so the writer process redoes the frame in a new session."""
    from woof.hex import history_encode
    monkeypatch.setenv(history_direct.DIRECT_ENVIRONMENT, "image")
    monkeypatch.setattr(history_direct, "_say", lambda line: None)
    monkeypatch.setattr(history_direct, "image_out_of_room", lambda error: True)
    monkeypatch.setattr(history_encode, "active", lambda: object())
    target = tmp_path / "frame.nc"

    def write(path):
        Path(path).write_bytes(b"z" * 100)
        if Path(path).parent == image_dir:
            raise RuntimeError("NetCDF: HDF error")
        return {"path": str(path), "bytes": 100}

    with pytest.raises(history_direct.ImageNoRoom, match="nothing was published"):
        history_writer.atomic_write(write, target)
    assert not target.exists() and not list(image_dir.iterdir())
    value, _ = history_writer.write_frame(write, (target,))
    assert target.read_bytes() == b"z" * 100 and value["path"] == str(target)


def test_too_little_room_for_the_image_is_said_before_the_frame(tmp_path, image_dir, monkeypatch):
    monkeypatch.setenv(history_direct.DIRECT_ENVIRONMENT, "image")
    said = []
    monkeypatch.setattr(history_direct, "_say", said.append)
    monkeypatch.setattr(history_direct, "_free_bytes", lambda folder: 1 << 20)
    timings = {}
    history_writer.atomic_write(lambda p: Path(p).write_bytes(b"q" * 10), tmp_path / "f.nc", timings=timings)
    assert timings["direct_route"] == "behind" and "GiB free" in timings["image_refused"]
    assert len(said) == 1 and "not from a memory image" in said[0]


def test_a_full_disk_on_the_image_route_is_said_plainly_and_publishes_nothing(tmp_path, image_dir, monkeypatch):
    monkeypatch.setenv(history_direct.DIRECT_ENVIRONMENT, "image")

    def full(self, view, offset, length):
        raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
    monkeypatch.setattr(history_direct.ImageCopy, "_write", full)
    target = tmp_path / "cuda-history.2026-11-25_12.00.00.nc"
    with pytest.raises(OSError) as raised:
        history_writer.atomic_write(_netcdf_writer(cells=50_000), target)
    assert raised.value.errno == errno.ENOSPC
    assert f"no space left on {tmp_path}" in str(raised.value) and "nothing was published" in str(raised.value)
    assert not target.exists() and not history_writer.durable_marker(target).exists()
    assert not list(tmp_path.glob(".*.tmp")) and not list(image_dir.iterdir())


_KILLED = """
import sys, time
from pathlib import Path
from woof.hex import history_writer
def slow(path):
    with open(path, "wb") as stream:
        for _ in range(400):
            stream.write(b"k" * (1 << 20)); stream.flush(); time.sleep(0.01)
        Path(sys.argv[2]).write_text("writing")
        time.sleep(60)
history_writer.atomic_write(slow, Path(sys.argv[1]))
"""


def test_a_writer_killed_mid_frame_leaves_no_image_and_publishes_nothing(tmp_path, image_dir, monkeypatch):
    monkeypatch.setenv(history_direct.DIRECT_ENVIRONMENT, "image")
    target, signal = tmp_path / "cuda-history.2026-11-25_12.00.00.nc", tmp_path / "writing"
    child = subprocess.Popen([sys.executable, "-c", _KILLED, str(target), str(signal)], env=dict(os.environ))
    try:
        deadline = time.monotonic() + 60
        while not signal.exists() and time.monotonic() < deadline and child.poll() is None:
            time.sleep(0.05)
        assert signal.exists()
        images = list(image_dir.iterdir())
        assert len(images) == 1 and images[0].name.startswith(f"{history_direct.IMAGE_PREFIX}{child.pid}-")
        child.kill()        # crash injection: only this test's own child
        child.wait(timeout=10)
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()
    assert not target.exists() and not history_writer.durable_marker(target).exists()
    assert history_direct.sweep_images() == [images[0].name]     # the next writer's start gives the RAM back
    assert not list(image_dir.iterdir())


def test_the_sweep_takes_only_images_of_writers_that_are_gone(image_dir):
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    gone = image_dir / f"{history_direct.IMAGE_PREFIX}{dead.pid}-a-x.nc"
    mine = image_dir / f"{history_direct.IMAGE_PREFIX}{os.getpid()}-b-x.nc"
    other = image_dir / "unrelated.nc"
    for path in (gone, mine, other):
        path.write_bytes(b"1")
    assert history_direct.sweep_images() == [gone.name]
    assert mine.exists() and other.exists()
    assert history_direct.sweep_images(pid=os.getpid()) == [mine.name]
    assert other.exists()


def test_a_misspelt_route_is_refused_by_name(monkeypatch):
    monkeypatch.setenv(history_direct.DIRECT_ENVIRONMENT, "o_direct")
    with pytest.raises(ValueError, match="direct, behind, image, off"):
        history_direct.route()


@pytest.mark.parametrize("chosen", ["behind", "image", "off"])
def test_the_mpas_route_stream_write_takes_the_same_route(tmp_path, image_dir, monkeypatch, chosen):
    """The MPAS route's bridge writes ``staged`` itself; its bytes reach the disk by the same route."""
    from woof.hex import restart_v842
    monkeypatch.setenv(history_direct.DIRECT_ENVIRONMENT, chosen)
    payload = np.random.default_rng(2).integers(0, 255, 40 * history_direct.MIB + 7, dtype=np.uint8).tobytes()
    asked = []

    def bridge(request, stage):
        asked.append(Path(request["path"]))
        Path(request["path"]).write_bytes(payload)
        return {"schema": "mpas-native-stream/v1"}
    monkeypatch.setattr(restart_v842, "_call", bridge)
    staged = tmp_path / "native.nc"
    restart_v842._call_direct({"path": str(staged)}, tmp_path, staged, append=False)
    assert staged.read_bytes() == payload
    assert restart_v842.last_direct["route"] == chosen
    assert (asked[0].parent == image_dir) == (chosen == "image")
    assert not list(image_dir.iterdir())


def test_the_mpas_route_refuses_an_append_from_an_image_by_name(tmp_path, image_dir, monkeypatch):
    from woof.hex import restart_v842
    monkeypatch.setenv(history_direct.DIRECT_ENVIRONMENT, "image")
    said = []
    monkeypatch.setattr(history_direct, "_say", said.append)
    staged = tmp_path / "native.nc"
    staged.write_bytes(b"record 0")

    def bridge(request, stage):
        with open(request["path"], "ab") as stream:
            stream.write(b" record 1")
        return {"schema": "mpas-native-stream/v1"}
    monkeypatch.setattr(restart_v842, "_call", bridge)
    restart_v842._call_direct({"path": str(staged)}, tmp_path, staged, append=True)
    assert staged.read_bytes() == b"record 0 record 1"
    assert restart_v842.last_direct["route"] == "behind"
    assert "append" in restart_v842.last_direct["image_refused"] and len(said) == 1


# --------------------------------------------------------------------------------------------- the direct route
def _driver_ready():
    refused = history_direct.vfd_refusal()
    if refused is not None:
        pytest.skip(f"gpuwm_direct is not in this build: {refused}")


_CHILD = r"""
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[3])
from woof.hex import history_direct, history_writer
import test_history_direct as here
timings = {}
history_writer.atomic_write(here._netcdf_writer(), Path(sys.argv[1]), timings=timings)
Path(sys.argv[2]).write_text(json.dumps({"engaged": history_direct.engaged(), "timings": timings}))
"""


def test_the_default_route_writes_through_gpuwm_direct_with_sec2s_bytes(tmp_path, monkeypatch):
    """Fails on 6ef265d6c: no driver, and the frame's bytes went through the page cache."""
    _driver_ready()
    monkeypatch.delenv(history_direct.DIRECT_ENVIRONMENT, raising=False)
    monkeypatch.setenv("WOOF_HEX_HISTORY_DIRECT_MIN_KIB", "64")
    assert history_direct.route() == "direct"
    monkeypatch.setattr(history_direct, "_probed", {})
    environment = history_direct.writer_environment(os.environ)
    assert environment["HDF5_DRIVER"] == "gpuwm_direct"
    target, receipt = tmp_path / "direct.nc", tmp_path / "receipt.json"
    subprocess.run([sys.executable, "-c", _CHILD, str(target), str(receipt), str(Path(__file__).parent)],
                   env=environment, check=True, timeout=300)
    row = __import__("json").loads(receipt.read_text())
    assert row["engaged"] and row["timings"]["direct_route"] == "direct"
    direct = row["timings"]["direct"]
    assert direct["opens"] >= 1 and direct["errors"] == 0
    if direct["direct_opens"]:
        assert direct["direct_bytes"] > 0.5 * target.stat().st_size     # the chunk bodies bypassed the page cache
        # and so did the small writes: held as pages, then written with O_DIRECT (a buffered write waited behind
        # every direct write in flight for the inode's lock, 45 s of a 15 km frame)
        assert direct["small_pages_written"] >= 1
        assert direct["direct_bytes"] >= target.stat().st_size
    monkeypatch.setenv(history_direct.DIRECT_ENVIRONMENT, "off")
    reference = tmp_path / "sec2.nc"
    history_writer.atomic_write(_netcdf_writer(), reference)
    assert _sha(target) == _sha(reference)


def test_a_build_without_the_driver_is_refused_by_name_and_goes_behind(tmp_path, monkeypatch):
    monkeypatch.delenv(history_direct.DIRECT_ENVIRONMENT, raising=False)
    said = []
    monkeypatch.setattr(history_direct, "_say", said.append)
    monkeypatch.setattr(history_direct, "vfd_refusal", lambda: "libx.so predates the gpuwm_direct driver")
    environment = history_direct.writer_environment({"PATH": os.environ.get("PATH", "")})
    assert environment[history_direct.DIRECT_ENVIRONMENT] == "behind" and "HDF5_DRIVER" not in environment
    assert len(said) == 1 and "predates the gpuwm_direct driver" in said[0] and "behind route" in said[0]


def test_a_process_whose_hdf5_has_no_driver_writes_behind_and_says_so_in_the_row(tmp_path, monkeypatch):
    monkeypatch.setenv(history_direct.DIRECT_ENVIRONMENT, "direct")
    monkeypatch.delenv("HDF5_DRIVER", raising=False)
    timings = {}
    history_writer.atomic_write(lambda p: Path(p).write_bytes(b"w" * 10), tmp_path / "f.nc", timings=timings)
    assert timings["direct_route"] == "behind" and "does not write through gpuwm_direct" in timings["direct_refused"]


def _frame(cells=60_000, edges=180_000, levels=6, soil=4, seed=11):
    from woof.hex.drivers import run_cuda_v841_full_physics_x4 as proof
    rng = np.random.default_rng(seed)
    arrays = {name: rng.uniform(0, 0.02, (levels, cells)).astype(np.float32).round(4) for name in proof.SCALAR_NAMES}
    arrays.update(theta=rng.uniform(250, 320, (levels, cells)).astype(np.float32).round(2),
                  normal_u=rng.standard_normal((levels, edges)).astype(np.float32).round(2),
                  w=rng.standard_normal((levels + 1, cells)).astype(np.float32).round(2),
                  smois=rng.uniform(0, 0.4, (soil, cells)).astype(np.float32).round(3),
                  t2=rng.uniform(250, 320, cells).astype(np.float32).round(2))
    static = {"indexToCellID": np.arange(1, cells + 1, dtype=np.int32),
              "latCell": rng.uniform(-1, 1, cells).astype(np.float32), "lonCell": rng.uniform(0, 6, cells).astype(np.float32),
              "ter": rng.uniform(0, 3000, cells).astype(np.float32), "indexToEdgeID": np.arange(1, edges + 1, dtype=np.int32),
              "latEdge": rng.uniform(-1, 1, edges).astype(np.float32), "lonEdge": rng.uniform(0, 6, edges).astype(np.float32)}
    return {"arrays": arrays, "valid_time": "2026-11-25_12:00:00"}, static


@pytest.fixture
def mesh(monkeypatch):
    from woof.hex.drivers import run_cuda_v841_full_physics_x4 as proof
    for name, value in (("N_CELLS", 60_000), ("N_EDGES", 180_000), ("N_LEVELS", 6), ("N_INTERFACES", 7),
                        ("N_SOIL_LEVELS", 4)):
        monkeypatch.setattr(proof, name, value)
    return proof


def test_both_writer_routes_write_the_in_process_bytes_through_the_driver(tmp_path, mesh, monkeypatch):
    """The one-card route (BackgroundWriter) and the rank route (the pipeline) both start their writer with the driver
    and publish the bytes the forecast's own in-process write gives (sec2, the off route)."""
    _driver_ready()
    proof = mesh
    monkeypatch.delenv(history_direct.DIRECT_ENVIRONMENT, raising=False)
    monkeypatch.delenv(history_writer.ENVIRONMENT, raising=False)
    monkeypatch.setenv("WOOF_HEX_HISTORY_DIRECT_MIN_KIB", "64")
    monkeypatch.setenv("WOOF_HEX_HISTORY_SPOOL", str(tmp_path / "maps"))
    snapshot, static = _frame()
    (tmp_path / "ref").mkdir()
    reference = tmp_path / "ref" / "cuda-history.2026-11-25_12.00.00.nc"
    proof.write_snapshot_netcdf(reference, {**snapshot, "arrays": dict(snapshot["arrays"])}, static)
    # one-card route
    (tmp_path / "card").mkdir()
    one = tmp_path / "card" / reference.name
    writer = history_writer.open_writer(proof.write_snapshot_netcdf)
    assert writer.direct_route == "direct"
    writer.result(writer.submit(one, {**snapshot, "arrays": {k: v.copy() for k, v in snapshot["arrays"].items()}},
                                static))
    writer.close()
    assert writer.receipt()["broken"] is None
    assert _sha(one) == _sha(reference)
    # rank route
    from woof.hex.drivers import samehost_forecast_v841 as samehost
    (tmp_path / "ranks").mkdir()
    ranked = tmp_path / "ranks" / reference.name
    records, hashes = {}, {}
    pipeline = samehost._AsyncHistoryWriter(proof.write_snapshot_netcdf, proof.array_sha256, records, hashes,
                                            workers=1, species=tuple(proof.SCALAR_NAMES))
    pipeline.submit(0, ranked, lambda: ({**snapshot, "arrays": {k: v.copy() for k, v in snapshot["arrays"].items()},
                                         "receipt": {"step": 0}}, static)).result(timeout=300)
    pipeline.close()
    # The rank route's frame carries its step (the hour-0 provenance text): its in-process reference does too.
    hour0 = tmp_path / "ref" / "hour0.nc"
    proof.write_snapshot_netcdf(hour0, {**snapshot, "arrays": dict(snapshot["arrays"]), "receipt": {"step": 0}}, static)
    assert _sha(ranked) == _sha(hour0)
    timings = records["0"]["pipeline"]
    assert timings["direct_route"] == "direct" and timings["direct"]["errors"] == 0
    assert pipeline.receipt()["direct_route"] == "direct"


def test_the_mpas_route_refuses_the_driver_by_name_and_goes_behind(tmp_path, monkeypatch):
    """rw_mpas_stream writes its files without HDF5's file driver (it ignored a driver that does not exist)."""
    from woof.hex import restart_v842
    monkeypatch.setenv(history_direct.DIRECT_ENVIRONMENT, "direct")
    monkeypatch.setattr(restart_v842, "_BRIDGE_DIRECT_REFUSED", {})
    said = []
    monkeypatch.setattr(history_direct, "_say", said.append)

    def bridge(request, stage):
        Path(request["path"]).write_bytes(b"stream")
        return {"schema": "mpas-native-stream/v1"}
    monkeypatch.setattr(restart_v842, "_call", bridge)
    for k in range(2):
        staged = tmp_path / f"native{k}.nc"
        restart_v842._call_direct({"path": str(staged)}, tmp_path, staged, append=False)
        assert staged.read_bytes() == b"stream"
        assert restart_v842.last_direct["route"] == "behind"
        assert "rw_mpas_stream" in restart_v842.last_direct["direct_refused"]
    assert len(said) == 1 and "not used on the MPAS route" in said[0]


_REFUSED = r"""
import json, resource, signal, sys
from pathlib import Path
sys.path.insert(0, sys.argv[3])
from woof.hex import history_direct, history_writer
import test_history_direct as here
signal.signal(signal.SIGXFSZ, signal.SIG_IGN)          # a write past the limit fails with EFBIG instead
resource.setrlimit(resource.RLIMIT_FSIZE, (4 << 20, resource.getrlimit(resource.RLIMIT_FSIZE)[1]))
before = history_direct.vfd_stats()
try:
    history_writer.atomic_write(here._netcdf_writer(), Path(sys.argv[1]))
    raised = None
except (OSError, RuntimeError) as error:
    raised = f"{type(error).__name__}: {error}"
after = history_direct.vfd_stats()
Path(sys.argv[2]).write_text(json.dumps({"raised": raised, "errors": after["errors"] - before["errors"],
                                         "last_errno": after["last_errno"], "engaged": history_direct.engaged()}))
"""


def test_a_direct_write_the_disk_refuses_fails_the_frame_and_publishes_nothing(tmp_path, monkeypatch):
    """A direct write refused by the kernel (here EFBIG, past a 4 MiB file-size limit) fails the frame at HDF5's next
    call; the temporary file goes and nothing is published. A full disk takes the same path (ENOSPC), and the writer
    then names the folder and its free bytes (``_write_failure``)."""
    _driver_ready()
    monkeypatch.delenv(history_direct.DIRECT_ENVIRONMENT, raising=False)
    monkeypatch.setenv("WOOF_HEX_HISTORY_DIRECT_MIN_KIB", "64")
    monkeypatch.setattr(history_direct, "_probed", {})
    environment = history_direct.writer_environment(os.environ)
    assert environment["HDF5_DRIVER"] == "gpuwm_direct"
    target, receipt = tmp_path / "cuda-history.2026-11-25_12.00.00.nc", tmp_path / "receipt.json"
    subprocess.run([sys.executable, "-c", _REFUSED, str(target), str(receipt), str(Path(__file__).parent)],
                   env=environment, check=True, timeout=300)
    row = __import__("json").loads(receipt.read_text())
    assert row["engaged"] and row["raised"] is not None
    assert row["errors"] >= 1 and row["last_errno"] == errno.EFBIG
    # Fails before check 2's fix: the frame said only "RuntimeError: NetCDF: HDF error".
    assert row["raised"].startswith("OSError") and "refused a write (EFBIG" in row["raised"], row["raised"]
    assert "nothing was published" in row["raised"]
    assert not target.exists() and not history_writer.durable_marker(target).exists()
    assert not list(tmp_path.glob(".*.tmp"))


@pytest.mark.parametrize("code, words", [(errno.EIO, "refused a write (EIO"), (errno.ENOSPC, "no space left on"),
                                         (errno.EDQUOT, "no space left on"),
                                         (errno.ENOMEM, "no memory for the gpuwm_direct driver's write buffers")])
def test_an_errno_the_driver_counted_is_said_in_words(tmp_path, monkeypatch, code, words):
    """Fails before check 2's fix: the driver's counters were read after the failure was named, so an EIO, a write
    that failed at close and a buffer with no memory said only "NetCDF: HDF error"."""
    monkeypatch.setattr(history_direct, "engaged", lambda: True)
    monkeypatch.setattr(history_writer, "_disk_refuses", lambda folder: None)   # the folder itself has room
    counts = iter([{"errors": 0, "last_errno": 0}, {"errors": 1, "last_errno": code}])
    monkeypatch.setattr(history_direct, "vfd_stats", lambda: next(counts))
    monkeypatch.setattr(history_direct, "vfd_delta", lambda before: {"route": "direct", "errors": 1,
                                                                     "last_errno": code, "refused_opens": 0})
    target = tmp_path / "cuda-history.2026-11-25_12.00.00.nc"

    def write(path):
        Path(path).write_bytes(b"x" * 9000)
        raise RuntimeError("NetCDF: HDF error")
    timings = {}
    with pytest.raises(OSError) as raised:
        history_writer.atomic_write(write, target, timings=timings)
    assert raised.value.errno == code and words in str(raised.value) and "nothing was published" in str(raised.value)
    assert "NetCDF: HDF error" in str(raised.value)               # and the writer's own words, after
    assert timings["direct"]["last_errno"] == code
    assert not target.exists() and not list(tmp_path.glob(".*.tmp"))


def test_every_route_publishes_files_with_sec2s_mode(tmp_path, image_dir, monkeypatch):
    """Fails before check 2's fix: the image route published its files 0600, where sec2 makes them 0666 less the
    umask."""
    old = os.umask(0o022)
    try:
        modes = {}
        for chosen in ("off", "behind", "image"):
            monkeypatch.setenv(history_direct.DIRECT_ENVIRONMENT, chosen)
            target = tmp_path / chosen / "cuda-history.2026-11-25_12.00.00.nc"
            target.parent.mkdir()
            history_writer.atomic_write(_netcdf_writer(cells=20_000), target)
            modes[chosen] = os.stat(target).st_mode & 0o777
    finally:
        os.umask(old)
    assert modes == {"off": 0o644, "behind": 0o644, "image": 0o644}


def test_a_plugin_folder_others_can_write_is_not_used(tmp_path, monkeypatch):
    """Fails before check 2's fix: a folder made beforehand with mode 0777 was taken as found, so anyone could swap
    the library HDF5 loads into the writer."""
    import tempfile
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    said = []
    monkeypatch.setattr(history_direct, "_say", said.append)
    library = tmp_path / "libhex_history_deflate.so"
    library.write_bytes(b"\x7fELF")
    tag = hashlib.sha256(str(library).encode()).hexdigest()[:12]
    planted = tmp_path / f"gpuwm-hex-vfd-{os.getuid()}-{tag}"
    planted.mkdir()
    os.chmod(planted, 0o777)
    monkeypatch.setattr(history_direct, "_fresh_by_library", {}, raising=False)
    folder = history_direct.plugin_folder(library)
    assert history_direct.plugin_folder(library) == folder        # the probe and the writer share one, said once
    assert folder != planted and folder.parent == tmp_path
    assert os.stat(folder).st_mode & 0o077 == 0 and os.stat(folder).st_uid == os.getuid()
    assert os.readlink(folder / history_direct.VFD_FILE) == str(library)
    assert not list(planted.iterdir())                       # nothing was put into the planted folder
    assert len(said) == 1 and "has mode 0777" in said[0]
    # A private folder of this user's own is used again, with no line.
    os.chmod(planted, 0o700)
    assert history_direct.plugin_folder(library) == planted and len(said) == 1


def test_the_printed_driver_bound_is_the_pool_and_the_held_pages(monkeypatch):
    """Fails before check 2's fix: the bound said 2.2 GiB while buffers rounded up to 4 MiB, counted only by the bytes
    in use, and a free list as large again beside the queue could hold about 2.5 GiB."""
    monkeypatch.delenv("WOOF_HEX_HISTORY_DIRECT_QUEUE_MIB", raising=False)
    monkeypatch.delenv("WOOF_HEX_HISTORY_DIRECT_SMALL_MIB", raising=False)
    assert history_direct.direct_memory_bytes() == (1024 + 128 + 2) * history_direct.MIB
    monkeypatch.setenv("WOOF_HEX_HISTORY_DIRECT_QUEUE_MIB", "256")
    assert history_direct.direct_memory_bytes() == (256 + 128 + 2) * history_direct.MIB


_POOL = r"""
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[3])
from woof.hex import history_direct, history_writer
import test_history_direct as here
timings = {}
history_writer.atomic_write(here._netcdf_writer(cells=600_000), Path(sys.argv[1]), timings=timings)
Path(sys.argv[2]).write_text(json.dumps(timings["direct"]))
"""


def _disk_folder(name: str) -> Path:
    """A folder on a disk that keeps a page cache (beside the tests; tmp_path can be tmpfs)."""
    folder = Path(__file__).resolve().parent / f".{name}-{os.getpid()}-{uuid.uuid4().hex[:6]}"
    folder.mkdir()
    return folder


def test_the_driver_holds_no_more_than_its_pool_through_a_real_frame(tmp_path, monkeypatch):
    _driver_ready()
    monkeypatch.delenv(history_direct.DIRECT_ENVIRONMENT, raising=False)
    monkeypatch.setenv("WOOF_HEX_HISTORY_DIRECT_MIN_KIB", "64")
    monkeypatch.setenv("WOOF_HEX_HISTORY_DIRECT_QUEUE_MIB", "8")
    monkeypatch.setattr(history_direct, "_probed", {})
    environment = history_direct.writer_environment(os.environ)
    folder = _disk_folder("pool")
    try:
        target, receipt = folder / "frame.nc", tmp_path / "receipt.json"
        subprocess.run([sys.executable, "-c", _POOL, str(target), str(receipt), str(Path(__file__).parent)],
                       env=environment, check=True, timeout=300)
        direct = __import__("json").loads(receipt.read_text())
        if not direct["direct_opens"]:
            pytest.skip("this disk does not take O_DIRECT")
        assert direct["direct_writes"] >= 4 and direct["errors"] == 0
        assert 0 < direct["pool_peak_bytes"] <= 8 * history_direct.MIB
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def _resident_pages(path: Path) -> int:
    """Pages of ``path`` in the page cache (mincore)."""
    import ctypes
    import mmap
    size = path.stat().st_size
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    with open(path, "rb") as stream, mmap.mmap(stream.fileno(), size, prot=mmap.PROT_READ) as mapped:
        pages = -(-size // mmap.PAGESIZE)
        vector = (ctypes.c_ubyte * pages)()
        words = np.frombuffer(mapped, dtype=np.uint8)            # the map's own address (no page is touched)
        try:
            if libc.mincore(words.ctypes.data, size, vector) != 0:
                raise OSError(ctypes.get_errno(), "mincore")
        finally:
            del words
        return sum(v & 1 for v in vector)


def test_the_post_mark_digest_leaves_none_of_the_frame_in_the_page_cache(monkeypatch):
    """Fails before check 2's fix: the whole-file SHA-256 after the mark read the frame back through the page cache
    and left all of it there (835.7 of 835.7 MB after a 60 km frame)."""
    from woof.hex import file_digest
    monkeypatch.setenv(history_direct.DIRECT_ENVIRONMENT, "off")
    monkeypatch.setenv("WOOF_HEX_DIGEST_CACHE", "off")
    folder = _disk_folder("cache")
    try:
        write = _netcdf_writer(cells=400_000)

        def framed(path, *, _hash_file=True):
            return write(path)
        framed.__history_digest__ = file_digest.sha256_file
        probe = folder / "probe.bin"
        with open(probe, "wb") as stream:
            stream.write(os.urandom(4 << 20))
            stream.flush()
            os.fsync(stream.fileno())            # a dirty page is never dropped
        with open(probe, "rb") as stream:
            stream.read()
            os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        if _resident_pages(probe):
            pytest.skip("this folder's pages cannot be dropped (tmpfs keeps every page)")
        target = folder / "cuda-history.2026-11-25_12.00.00.nc"
        record = history_writer.atomic_write(framed, target)
        assert _resident_pages(target) == 0
        assert record["sha256"] == _sha(target)
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def test_a_disk_that_refuses_the_direct_write_is_said_once_and_written_as_sec2(tmp_path, monkeypatch):
    monkeypatch.setattr(history_direct, "engaged", lambda: True)
    monkeypatch.setattr(history_direct, "vfd_stats", lambda: {})
    monkeypatch.setattr(history_direct, "vfd_delta", lambda before: {"route": "direct", "errors": 0,
                                                                     "refused_opens": 1,
                                                                     "refused_errno": errno.EINVAL})
    monkeypatch.setattr(history_writer, "_REFUSAL_SAID", set(), raising=False)
    said = []
    monkeypatch.setattr(history_direct, "_say", said.append)
    for hour in (12, 13):
        timings = {}
        history_writer.atomic_write(lambda p: Path(p).write_bytes(b"w" * 10),
                                    tmp_path / f"cuda-history.2026-11-25_{hour}.00.00.nc", timings=timings)
        assert "refused the gpuwm_direct driver's O_DIRECT write (Invalid argument)" in timings["direct_refused"]
    assert len(said) == 1 and "page cache as sec2 writes them" in said[0]


def test_a_writer_at_its_memory_limit_says_so_where_hdf5_says_only_hdf_error(tmp_path, monkeypatch):
    """Check 2's rerun: at RLIMIT_AS HDF5's own allocations failed and the frame said only "NetCDF: HDF error"."""
    import resource
    monkeypatch.setattr(history_writer, "_disk_refuses", lambda folder: None)
    target = tmp_path / "cuda-history.2026-11-25_12.00.00.nc"

    def write(path):
        Path(path).write_bytes(b"x" * 100)
        raise RuntimeError("NetCDF: HDF error")
    monkeypatch.setattr(history_writer, "_SHORT_BYTES", 0, raising=False)    # no limit is near: the error as it was
    with pytest.raises(RuntimeError, match="^NetCDF: HDF error$"):
        history_writer.atomic_write(write, target)
    monkeypatch.setattr(history_writer, "_SHORT_BYTES", 512 << 20, raising=False)
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    with open("/proc/self/status") as stream:
        size = next(int(line.split()[1]) * 1024 for line in stream if line.startswith("VmSize:"))
    monkeypatch.setattr(resource, "getrlimit", lambda which: (size + (64 << 20), hard) if which == resource.RLIMIT_AS
                        else (soft, hard))
    with pytest.raises(OSError) as raised:
        history_writer.atomic_write(write, target)
    assert raised.value.errno == errno.ENOMEM and "ran out of memory" in str(raised.value)
    assert "RLIMIT_AS" in str(raised.value) and "nothing was published" in str(raised.value)
    assert not target.exists()


def test_writes_with_no_memory_for_their_buffer_are_said_in_one_line(tmp_path, monkeypatch):
    """The driver writes such a write through the page cache (same bytes); the frame says how many, by name."""
    monkeypatch.setattr(history_direct, "engaged", lambda: True)
    monkeypatch.setattr(history_direct, "vfd_stats", lambda: {})
    monkeypatch.setattr(history_direct, "vfd_delta", lambda before: {"route": "direct", "errors": 0,
                                                                     "refused_opens": 0, "nomem_buffered_writes": 3})
    said = []
    monkeypatch.setattr(history_direct, "_say", said.append)
    timings = {}
    history_writer.atomic_write(lambda p: Path(p).write_bytes(b"w" * 10), tmp_path / "f.nc", timings=timings)
    assert "no memory for 3 of the gpuwm_direct driver's aligned buffers (ENOMEM)" in timings["direct_nomem"]
    assert len(said) == 1 and "the same bytes" in said[0] and (tmp_path / "f.nc").read_bytes() == b"w" * 10


def test_a_dead_writers_hidden_temporaries_are_removed_at_the_next_start(tmp_path, monkeypatch):
    """Fails before check 2's fix: a writer killed mid-frame left its hidden ``.tmp`` (up to 13.5 GB) for good."""
    import socket
    monkeypatch.setattr(history_writer, "_SWEPT_TEMPORARY_FOLDERS", set(), raising=False)
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    tag = hashlib.sha256(socket.gethostname().encode("utf-8", "replace")).hexdigest()[:8]
    name = "cuda-history.2026-11-25_12.00.00.nc"
    gone = tmp_path / f".{name}.h{tag}-p{dead.pid}-{uuid.uuid4().hex}.tmp"
    gone_mark = tmp_path / f".{name}.durable.json.h{tag}-p{dead.pid}-{uuid.uuid4().hex}.tmp"
    alive = tmp_path / f".{name}.h{tag}-p{os.getppid()}-{uuid.uuid4().hex}.tmp"
    elsewhere = tmp_path / f".{name}.h{'0' * 8 if tag != '0' * 8 else '1' * 8}-p{dead.pid}-{uuid.uuid4().hex}.tmp"
    legacy = tmp_path / f".{name}.{uuid.uuid4().hex}.tmp"
    for path in (gone, gone_mark, alive, elsewhere, legacy):
        path.write_bytes(b"part of a frame")
    history_writer.atomic_write(lambda p: Path(p).write_bytes(b"f" * 10), tmp_path / "cuda-history.2026-11-25_13.00.00.nc")
    assert not gone.exists() and not gone_mark.exists()
    assert alive.exists() and elsewhere.exists() and legacy.exists()


def test_a_frames_hidden_names_carry_this_host_and_process(tmp_path):
    tmp = history_writer._temporary(tmp_path / "cuda-history.2026-11-25_12.00.00.nc")
    found = history_writer._TEMPORARY.match(tmp.name)
    assert found and found["host"] == history_writer._HOST_TAG and int(found["pid"]) == os.getpid()
    assert tmp.name.startswith(".cuda-history.2026-11-25_12.00.00.nc.") and tmp.name.endswith(".tmp")


_KILLED_DIRECT = r"""
import sys, time
from pathlib import Path
import numpy as np
from netCDF4 import Dataset
from woof.hex import history_writer
def slow(path):
    rng = np.random.default_rng(3)
    with Dataset(path, "w", format="NETCDF4_CLASSIC") as data:
        data.createDimension("nCells", 400_000)
        data.createDimension("nVertLevels", 10)
        for k in range(3):
            variable = data.createVariable(f"v{k}", "f4", ("nCells", "nVertLevels"), zlib=True, complevel=1)
            variable[:] = rng.standard_normal((400_000, 10)).astype(np.float32)
            data.sync()
        Path(sys.argv[2]).write_text("writing")
        time.sleep(60)
    return {"path": str(path)}
history_writer.atomic_write(slow, Path(sys.argv[1]))
"""


def test_a_writer_killed_mid_frame_on_the_direct_route_publishes_nothing(tmp_path, monkeypatch):
    _driver_ready()
    monkeypatch.delenv(history_direct.DIRECT_ENVIRONMENT, raising=False)
    monkeypatch.setenv("WOOF_HEX_HISTORY_DIRECT_MIN_KIB", "64")
    monkeypatch.setattr(history_direct, "_probed", {})
    environment = history_direct.writer_environment(os.environ)
    assert environment["HDF5_DRIVER"] == "gpuwm_direct"
    target, signal = tmp_path / "cuda-history.2026-11-25_12.00.00.nc", tmp_path / "writing"
    child = subprocess.Popen([sys.executable, "-c", _KILLED_DIRECT, str(target), str(signal)], env=environment)
    try:
        deadline = time.monotonic() + 120
        while not signal.exists() and time.monotonic() < deadline and child.poll() is None:
            time.sleep(0.05)
        assert signal.exists()
        assert list(tmp_path.glob(".*.tmp"))       # the frame is part written, under its hidden name
        child.kill()        # crash injection: only this test's own child
        child.wait(timeout=10)
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()
    assert not target.exists() and not history_writer.durable_marker(target).exists()
    assert not list(tmp_path.glob("cuda-history*"))

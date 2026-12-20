"""The history frame pipeline: one writer process per forecast, frames read in place, bounded back-pressure."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import threading
import time
from collections.abc import Mapping

import numpy as np
import pytest

from woof.hex import history_pipeline, history_spool, history_writer
from woof.hex.drivers import samehost_forecast_v841 as samehost

pytestmark = pytest.mark.skipif(not os.path.isdir("/proc/self"), reason="the writer process maps tmpfs files (Linux)")

# --- a stand-in writer the writer process imports by this module's name --------------------------------------------
SCALAR_NAMES = ("qv", "qc", "qr")
LABEL = "module default"


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_frame(path, snapshot, static, *, _hash_file=True):
    """Every array's words in sorted order, then what the writer saw (species row, label, step)."""
    arrays = snapshot["arrays"]
    order = []
    receipt = snapshot.get("receipt") or {}
    if receipt.get("die"):
        os._exit(3)
    trace = receipt.get("trace")
    with open(path, "wb") as stream:
        for name in sorted(arrays):
            value = np.asarray(arrays[name])
            if trace:
                Path(trace, f"read-{name}").write_text("x")
            stream.write(value.tobytes())
            order.append(name)
        if receipt.get("hold"):
            while not Path(receipt["hold"]).exists():
                time.sleep(0.05)
        stream.write(json.dumps({"order": order, "species": list(SCALAR_NAMES), "label": LABEL,
                                 "step": receipt.get("step"), "static": sorted(static or {})}).encode())
    record = {"path": str(path), "bytes": Path(path).stat().st_size}
    if _hash_file:
        record["sha256"] = _sha(path)
    return record


write_frame.__history_digest__ = _sha


def _array_sha(value):
    array = np.ascontiguousarray(np.asarray(value))
    return hashlib.sha256(array.tobytes()).hexdigest()


def _arrays(seed, cells=50, levels=4):
    rng = np.random.default_rng(seed)
    return {"theta": rng.uniform(250, 320, (levels, cells)).astype(np.float32),
            "qv": rng.uniform(0, 0.02, (levels, cells)).astype(np.float32),
            "t2": rng.uniform(250, 320, cells).astype(np.float32),
            "normal_u": rng.standard_normal((levels, 2 * cells)).astype(np.float32)}


@pytest.fixture
def maps(tmp_path, monkeypatch):
    root = tmp_path / "maps"
    monkeypatch.setenv(history_pipeline.ROOT_ENVIRONMENT, str(root))
    monkeypatch.setenv(history_pipeline.SAMPLE_ENVIRONMENT, "0.2")
    monkeypatch.delenv(history_pipeline.ENVIRONMENT, raising=False)
    return root


def _writer(tmp_path, *, workers=2, species=None, lines=None, **kwargs):
    records, hashes, gates = {}, {}, {}
    writer = samehost._AsyncHistoryWriter(write_frame, _array_sha, records, hashes, workers=workers,
                                          ready_path=tmp_path / "history-ready.jsonl", gates=gates,
                                          species=species, describe=lambda step: f"f{step:03d}", **kwargs)
    if lines is not None:
        writer._pipeline.log = lines.append
    return writer, records, hashes


def _capture(writer, step, path, arrays, **receipt):
    def gather():
        return arrays

    def build(gathered):
        return {"arrays": dict(gathered), "receipt": {"step": step, **receipt}}, {"latCell": np.zeros(3)}
    return writer.capture(step, path, gather, build)


def test_one_writer_process_writes_every_frame_in_place(tmp_path, maps):
    out = tmp_path / "out"
    out.mkdir()
    writer, records, hashes = _writer(tmp_path)
    frames = {step: _arrays(step) for step in (0, 40, 80)}
    futures = {step: _capture(writer, step, out / f"h{step}.nc", {k: v.copy() for k, v in frames[step].items()})
               for step in frames}
    results = {step: future.result(timeout=60) for step, future in futures.items()}
    receipt = writer.receipt()
    writer.close()
    assert receipt["writer_process"]["pid"] and receipt["frames_in_flight"] == 2
    for step, arrays in frames.items():
        path = out / f"h{step}.nc"
        body = b"".join(arrays[name].tobytes() for name in sorted(arrays))
        assert path.read_bytes().startswith(body)
        assert results[step]["sha256"] == _sha(path) and history_writer.durable_marker(path).is_file()
        assert hashes[str(step)] == {name: _array_sha(arrays[name]) for name in arrays}
        assert records[str(step)]["handoff"]["mode"] == "frame-map"
        timings = records[str(step)]["pipeline"]
        # The mark is written before the digest (the digest is not in this span). The span's disk syncs are
        # the disk's time, not the pipeline's: on a loaded, nearly full disk one fsync alone took 5.9 s
        # (2 Dec 2026), so the bound adds the measured sync times and keeps 5 s for everything else.
        disk = sum(timings.get(key, 0.0) for key in ("fsync_seconds", "rename_seconds", "marker_seconds"))
        assert timings["durable_after_last_byte_seconds"] <= timings["write_seconds"] + disk + 5
        assert "sha256_seconds" in timings
    lines = [json.loads(line) for line in (tmp_path / "history-ready.jsonl").read_text().splitlines()]
    assert sorted(line["step"] for line in lines) == [0, 40, 80]
    assert all({"step", "path", "seconds", "utc"} <= set(line) for line in lines)
    # No spool and no frame map is left behind.
    assert not list(maps.glob(history_spool.FRAME_PREFIX + "*"))
    assert not list(maps.glob("hex-history-*"))


def test_the_runs_species_row_is_bound_for_the_writer(tmp_path, maps):
    """The 16-card TEMPO frame (26 Nov 2026) took the writer module's default species row: the run's row is bound
    in the writer process now (the parent never bound it on the module)."""
    out = tmp_path / "out"
    out.mkdir()
    tempo = ("qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr", "nc", "nwfa", "nifa", "ng", "volg")
    writer, _, _ = _writer(tmp_path, species=tempo)
    _capture(writer, 0, out / "h0.nc", _arrays(1)).result(timeout=60)
    bound = writer.receipt()["writer_process"]["species"]
    writer.close()
    written = json.loads(b"{" + (out / "h0.nc").read_bytes().rsplit(b"{", 1)[1])
    assert written["species"] == list(tempo) and bound["bound"] is True and bound["scheme"]


def test_a_row_that_cannot_be_bound_is_said_and_keeps_the_module_row(tmp_path, maps):
    out = tmp_path / "out"
    out.mkdir()
    lines = []
    writer, _, _ = _writer(tmp_path, species=("not_a_species",), lines=lines)
    _capture(writer, 0, out / "h0.nc", _arrays(1)).result(timeout=60)
    writer.close()
    written = json.loads(b"{" + (out / "h0.nc").read_bytes().rsplit(b"{", 1)[1])
    assert written["species"] == list(SCALAR_NAMES)
    assert writer.receipt()["writer_process"]["species"]["bound"] is False


def test_streamed_arrays_wait_for_each_field_and_never_for_names():
    released = {"a": threading.Event(), "b": threading.Event()}
    asked = []

    def get(name):
        asked.append(name)
        released[name].wait(120)
        return name.upper()
    arrays = history_pipeline.StreamedArrays(["b", "a"], get)
    assert list(arrays) == ["a", "b"] and len(arrays) == 2 and "a" in arrays and "z" not in arrays
    assert list(arrays.keys()) == ["a", "b"] and asked == []
    with pytest.raises(KeyError):
        arrays["z"]
    released["a"].set()
    assert arrays["a"] == "A"
    got = []
    thread = threading.Thread(target=lambda: got.append(arrays["b"]))
    thread.start()
    time.sleep(0.2)
    assert got == []
    released["b"].set()
    thread.join(120)
    assert got == ["B"]


def test_the_writer_starts_on_the_first_field_before_the_last_is_assembled(tmp_path, maps):
    out = tmp_path / "out"
    out.mkdir()
    trace = tmp_path / "trace"
    trace.mkdir()
    pipeline = history_pipeline.HistoryPipeline(write_frame, _array_sha, frames_in_flight=1, log=lambda line: None)
    frame = pipeline.reserve(5, out / "h5.nc")
    frame.declare(["a", "b"], meta={"receipt": {"step": 5, "trace": str(trace)}}, static={})
    a = frame.out("a", (3, 4), np.float32)
    a[...] = 1.5
    frame.ready("a", {"a": a})
    deadline = time.time() + 30
    while not (trace / "read-a").exists() and time.time() < deadline:
        time.sleep(0.05)
    assert (trace / "read-a").exists() and not (trace / "read-b").exists()
    assert not (out / "h5.nc").exists()
    b = frame.out("b", (2,), np.float64)
    b[...] = 2.5
    frame.ready("b", {"b": b})
    hashes = frame.finish()
    record = frame.future.result(timeout=30)
    pipeline.close()
    assert set(hashes) == {"a", "b"} and record["sha256"] == _sha(out / "h5.nc")
    assert (out / "h5.nc").read_bytes().startswith(a.tobytes() + b.tobytes())


def test_back_pressure_says_which_frame_waits_and_counts_the_seconds(tmp_path, maps):
    out = tmp_path / "out"
    out.mkdir()
    lines = []
    hold = tmp_path / "release"
    writer, _, _ = _writer(tmp_path, workers=1, lines=lines)
    first = _capture(writer, 0, out / "h0.nc", _arrays(1), hold=str(hold))
    threading.Timer(1.5, hold.touch).start()
    began = time.perf_counter()
    reservation = writer.reserve(40, out / "h40.nc")
    waited = time.perf_counter() - began
    second = writer.capture(40, out / "h40.nc", lambda: _arrays(2),
                            lambda gathered: ({"arrays": gathered, "receipt": {"step": 40}}, {}),
                            reservation=reservation)
    first.result(timeout=60)
    second.result(timeout=60)
    writer.close()
    behind = [line for line in lines if line.startswith("history writer behind:")]
    assert len(behind) == 1
    assert "f040 waits; 1 frames writing, oldest f000 for" in behind[0]
    assert behind[0].endswith("forecast paused until one is durable")
    assert waited >= 1.0 and writer.slot_wait_seconds >= 1.0
    assert writer.receipt()["waits"] and writer.receipt()["slot_wait_seconds"] >= 1.0
    assert any(line.startswith("history output memory bound: 1 frames x") for line in lines)


def test_a_gate_refusal_publishes_nothing_and_fails_the_run(tmp_path, maps):
    out = tmp_path / "out"
    out.mkdir()
    writer, _, _ = _writer(tmp_path)

    def refuse(gathered):
        raise ValueError("physical gate refused: negative theta")
    future = writer.capture(0, out / "h0.nc", lambda: _arrays(1), refuse)
    with pytest.raises(ValueError, match="gate refused"):
        future.result(timeout=60)
    with pytest.raises(RuntimeError, match="failed earlier"):
        _capture(writer, 40, out / "h40.nc", _arrays(2)).result(timeout=60)
    with pytest.raises(RuntimeError, match="history writer failed"):
        writer.close()
    assert not (out / "h0.nc").exists() and not history_writer.durable_marker(out / "h0.nc").exists()
    assert not list(out.glob(".*.tmp"))


def test_a_writer_process_that_dies_fails_its_frame_by_name(tmp_path, maps):
    out = tmp_path / "out"
    out.mkdir()
    writer, _, _ = _writer(tmp_path)
    future = _capture(writer, 0, out / "h0.nc", _arrays(1), die=True)
    with pytest.raises(RuntimeError, match="history writer process (ended|is gone)"):
        future.result(timeout=60)
    with pytest.raises(RuntimeError):
        writer.close()
    assert not (out / "h0.nc").exists()


def test_the_old_per_frame_child_is_still_there_when_asked(tmp_path, maps, monkeypatch):
    pytest.importorskip("netCDF4")
    from woof.hex.drivers import run_cuda_v841_full_physics_x4 as proof
    monkeypatch.setenv(history_pipeline.ENVIRONMENT, "off")
    maps.mkdir()
    snapshot, static = _small_frame(monkeypatch, proof, ("qv", "qc", "qr", "qi", "qs", "qg"))
    for route in ("old", "new"):
        out = tmp_path / route
        out.mkdir()
        records, hashes = {}, {}
        writer = samehost._AsyncHistoryWriter(proof.write_snapshot_netcdf, proof.array_sha256, records, hashes,
                                              workers=1, pipeline=route == "new")
        assert (writer.receipt() is None) == (route == "old")
        future = writer.submit(40, out / "h.nc", lambda: ({"arrays": {k: v.copy() for k, v in snapshot.items()},
                                                          "receipt": {"step": 40}}, static))
        assert future.result(timeout=120)["sha256"] == _sha(out / "h.nc")
        writer.close()
    # The same writer function and constants: the same bytes on both routes.
    assert _sha(tmp_path / "old" / "h.nc") == _sha(tmp_path / "new" / "h.nc")


def _small_frame(monkeypatch, proof, species):
    cells, edges, levels = 31, 93, 3
    for name, value in (("N_CELLS", cells), ("N_EDGES", edges), ("N_LEVELS", levels), ("N_INTERFACES", levels + 1),
                        ("N_SOIL_LEVELS", 0)):
        monkeypatch.setattr(proof, name, value)
    rng = np.random.default_rng(5)
    arrays = {name: rng.uniform(0, 1, (levels, cells)).astype(np.float32) for name in species}
    arrays["theta"] = rng.uniform(250, 320, (levels, cells)).astype(np.float32)
    arrays["normal_u"] = rng.standard_normal((levels, edges)).astype(np.float32)
    arrays["t2"] = rng.uniform(250, 320, cells).astype(np.float32)
    static = {"indexToCellID": np.arange(1, cells + 1, dtype=np.int32), "latCell": np.zeros(cells, np.float32),
              "lonCell": np.zeros(cells, np.float32), "ter": np.zeros(cells, np.float32),
              "indexToEdgeID": np.arange(1, edges + 1, dtype=np.int32), "latEdge": np.zeros(edges, np.float32),
              "lonEdge": np.zeros(edges, np.float32)}
    return arrays, static


def test_the_real_writer_gives_tempo_species_their_units(tmp_path, maps, monkeypatch):
    """The reproduced defect, on the forecast's own write_snapshot_netcdf: a tempo frame's nc, ng, ni, nifa, nr, nwfa
    and volg carry their declared units, and refl10cm_provenance names the run's scheme."""
    netCDF4 = pytest.importorskip("netCDF4")
    from woof.hex.drivers import run_cuda_v841_full_physics_x4 as proof
    from woof.hex.species_row import species_row_for_names
    cells, edges, levels = 31, 93, 3
    for name, value in (("N_CELLS", cells), ("N_EDGES", edges), ("N_LEVELS", levels), ("N_INTERFACES", levels + 1),
                        ("N_SOIL_LEVELS", 0)):
        monkeypatch.setattr(proof, name, value)
    tempo = ("qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr", "nc", "nwfa", "nifa", "ng", "volg")
    rng = np.random.default_rng(5)
    arrays = {name: rng.uniform(0, 1, (levels, cells)).astype(np.float32) for name in tempo}
    arrays["theta"] = rng.uniform(250, 320, (levels, cells)).astype(np.float32)
    static = {"indexToCellID": np.arange(1, cells + 1, dtype=np.int32), "latCell": np.zeros(cells, np.float32),
              "lonCell": np.zeros(cells, np.float32), "ter": np.zeros(cells, np.float32),
              "indexToEdgeID": np.arange(1, edges + 1, dtype=np.int32), "latEdge": np.zeros(edges, np.float32),
              "lonEdge": np.zeros(edges, np.float32)}
    out = tmp_path / "out"
    out.mkdir()
    records, hashes = {}, {}
    writer = samehost._AsyncHistoryWriter(proof.write_snapshot_netcdf, proof.array_sha256, records, hashes,
                                          workers=1, species=tempo)
    writer.submit(40, out / "h.nc", lambda: ({"arrays": {k: v.copy() for k, v in arrays.items()},
                                              "receipt": {"step": 40}}, static)).result(timeout=120)
    writer.close()
    row = species_row_for_names(tempo)
    with netCDF4.Dataset(out / "h.nc") as dataset:
        for name in ("nc", "ng", "ni", "nifa", "nr", "nwfa", "volg"):
            assert dataset.variables[name].units == row.declaration(name).units != ""
            assert np.array_equal(dataset.variables[name][0].T, arrays[name])
        assert "scheme=" + row.scheme_name in dataset.getncattr("refl10cm_provenance")


def _no_room(monkeypatch):
    real = history_spool._map_file

    def refuse(path, nbytes, *, create):
        if create:
            raise history_spool.NoRoom(28, "no room (test)")
        return real(path, nbytes, create=create)
    monkeypatch.setattr(history_spool, "_map_file", refuse)


def test_a_frame_that_never_gets_map_room_fails_by_name_at_the_limit(tmp_path, maps, monkeypatch):
    """Verify 1 (26 Nov 2026): with no older frame in flight each wait returned after 2 s and every field of every
    copy thread re-entered it, so the 3,600 s limit never fired and the frame waited forever, 4 lines a second."""
    monkeypatch.setenv(history_pipeline.ROOM_WAIT_ENVIRONMENT, "3")
    lines = []
    pipeline = history_pipeline.HistoryPipeline(write_frame, _array_sha, frames_in_flight=1, log=lines.append)
    frame = pipeline.reserve(5, tmp_path / "h5.nc")
    _no_room(monkeypatch)
    errors = []

    def field(name):
        try:
            frame.out(name, (64, 64), np.float32)
        except RuntimeError as error:
            errors.append((time.perf_counter(), str(error)))
    began = time.perf_counter()
    threads = [threading.Thread(target=field, args=(f"f{i}",)) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(120)
    assert len(errors) == 8, errors
    assert all("no room in" in text and "limit 3 s" in text for _, text in errors)
    assert max(at for at, _ in errors) - began < 10
    assert len([line for line in lines if "has no room in" in line]) == 1
    assert 2.5 <= frame.timings["room_wait_seconds"] < 10
    frame.cancel("test")
    pipeline.close()


def test_a_frame_larger_than_the_whole_map_folder_fails_at_once(tmp_path, maps, monkeypatch):
    pipeline = history_pipeline.HistoryPipeline(write_frame, _array_sha, frames_in_flight=1, log=lambda line: None)
    frame = pipeline.reserve(5, tmp_path / "h5.nc")
    _no_room(monkeypatch)
    monkeypatch.setattr(pipeline, "_room_total", lambda: 1000)
    began = time.perf_counter()
    with pytest.raises(RuntimeError, match="more than all of"):
        frame.out("big", (64, 64), np.float32)
    assert time.perf_counter() - began < 1
    frame.cancel("test")
    pipeline.close()


def test_a_dead_writer_gives_its_frames_maps_back(tmp_path, maps):
    """Verify 1 (26 Nov 2026): the frames a dead writer left unfinished kept their tmpfs maps until another run."""
    out = tmp_path / "out"
    out.mkdir()
    writer, _, _ = _writer(tmp_path)
    future = _capture(writer, 0, out / "h0.nc", _arrays(1), die=True)
    with pytest.raises(RuntimeError, match="history writer process (ended|is gone)"):
        future.result(timeout=60)
    assert not list(maps.glob(history_spool.FRAME_PREFIX + "*"))
    with pytest.raises(RuntimeError):
        writer.close()


class _SlowLast(Mapping):
    """A snapshot whose last field arrives only when the test releases it (a field still being copied)."""

    def __init__(self, arrays, gate):
        self._arrays, self._gate = arrays, gate

    def __getitem__(self, name):
        if name == max(self._arrays):
            assert self._gate.wait(120), "the last field was never released"
        return self._arrays[name]

    def __iter__(self):
        return iter(self._arrays)

    def __len__(self):
        return len(self._arrays)


def test_the_writer_encodes_the_first_fields_while_the_last_is_copied_into_the_map(tmp_path, maps):
    """Verify 2 (26 Nov 2026): on the 1-rank path and at f000 the writer started only once the whole frame was in
    the map, 24 s of the RTX 5090 host's 107 s for the 15 km L127 frame."""
    out = tmp_path / "out"
    out.mkdir()
    trace = tmp_path / "trace"
    trace.mkdir()
    gate = threading.Event()
    arrays = _arrays(3)
    writer, records, _ = _writer(tmp_path)
    future = writer.capture(0, out / "h0.nc", lambda: arrays,
                            lambda gathered: ({"arrays": _SlowLast(gathered, gate),
                                               "receipt": {"step": 0, "trace": str(trace)}}, {}))
    first = min(arrays)
    deadline = time.time() + 30
    while not (trace / f"read-{first}").exists() and time.time() < deadline:
        time.sleep(0.05)
    assert (trace / f"read-{first}").exists() and not (trace / f"read-{max(arrays)}").exists()
    gate.set()
    future.result(timeout=60)
    writer.close()
    body = b"".join(arrays[name].tobytes() for name in sorted(arrays))
    assert (out / "h0.nc").read_bytes().startswith(body)
    assert records["0"]["pipeline"]["map_copied_fields"] == len(arrays)


@pytest.mark.parametrize("locked", [False, True])
def test_a_dead_writers_failure_is_told_only_once_its_maps_are_released(locked):
    """Close 2 (27 Nov 2026, under load 90): a capture thread heard of a dead writer between the error being recorded
    and the frames' maps being released, and its caller saw the failure with the maps still in tmpfs. A caller that
    holds the pipeline's lock (reserve, the room wait) must not keep the reader from releasing them while it waits."""
    pipeline = object.__new__(history_pipeline.HistoryPipeline)
    pipeline._error, pipeline._settled, pipeline._cond = None, threading.Event(), threading.Condition()
    released = threading.Event()
    pipeline._fail(RuntimeError("history writer process ended (rc=-9)"), settled=False)
    told = []

    def caller():
        try:
            if locked:
                with pipeline._cond:
                    pipeline._raise_if_failed(locked=True)
            else:
                pipeline._raise_if_failed()
        except RuntimeError:
            told.append(released.is_set())

    thread = threading.Thread(target=caller)
    thread.start()
    time.sleep(0.3)
    assert not told                                   # not told while the maps are still held
    with pipeline._cond:                              # the reader takes the lock to release them
        released.set()
        pipeline._settled.set()
        pipeline._cond.notify_all()
    thread.join(timeout=10)
    assert told == [True]

"""Mapped history handoff preserves words and isolates child-side mutations."""
import pickle

import numpy as np
import pytest

from woof.hex import history_spool


@pytest.mark.parametrize("order", ["C", "F", "strided"])
def test_words_types_aliases_and_child_mutations(tmp_path, monkeypatch, order):
    monkeypatch.setenv("WOOF_HEX_HOST_COPY_THREADS", "4")
    words = np.array([0, 0x80000000, 0x7fc01234, 0x3f800000] * 300, dtype=np.uint32)
    array = words.view(np.float32).reshape(40, 30)
    if order == "F":
        array = array.copy(order="F")
    elif order == "strided":
        array = array[:, ::3]
    original = array.tobytes()
    payload = {"a": array, "same": array, "big_endian": np.arange(13, dtype=">i8"),
               "empty": np.empty((2, 0), dtype=np.float64), "step": 90}
    path = tmp_path / "frame.pkl"
    stats = history_spool.dump_payload(payload, path)
    before = path.with_suffix(".buffers").read_bytes()
    actual = history_spool.load_payload(path)
    assert actual["same"] is actual["a"]
    for name in ("a", "big_endian", "empty"):
        assert actual[name].dtype == payload[name].dtype
        assert actual[name].shape == payload[name].shape
        assert actual[name].tobytes() == payload[name].tobytes()
    actual["a"][0, 0] = 17
    assert array.tobytes() == original
    assert path.with_suffix(".buffers").read_bytes() == before
    assert actual["step"] == 90 and stats["mode"] == "mapped-protocol5"


@pytest.mark.parametrize("payload", [{"step": 10}, {"empty": np.empty(0)}])
def test_payload_without_nonempty_buffers(tmp_path, payload):
    path = tmp_path / "frame.pkl"
    history_spool.dump_payload(payload, path)
    actual = history_spool.load_payload(path)
    assert pickle.dumps(actual, protocol=5) == pickle.dumps(payload, protocol=5)


def test_partial_writes_are_completed(tmp_path, monkeypatch):
    write = history_spool.os.pwrite
    monkeypatch.setattr(history_spool.os, "pwrite", lambda fd, data, off: write(fd, data[:7], off))
    path = tmp_path / "frame.pkl"
    array = np.arange(101, dtype=np.float64)
    history_spool.dump_payload(array, path)
    assert history_spool.load_payload(path).tobytes() == array.tobytes()


def _open_descriptors():
    import os
    return len(os.listdir("/proc/self/fd"))


@pytest.mark.skipif(not __import__("os").path.isdir("/proc/self/fd"), reason="needs /proc/self/fd")
def test_frame_map_keeps_no_descriptor_and_the_writer_reads_the_same_words(tmp_path):
    """300 fields in a frame map hold no descriptor (3828bf241: Errno 24 at 1024), and the writer side's private
    maps read the assembly's words exactly, while its own writes never reach the map."""
    import sys
    if sys.version_info < (3, 13):
        pytest.skip("trackfd needs Python 3.13")
    before = _open_descriptors()
    frame = history_spool.FrameMap(tmp_path, 4)
    words = np.array([0, 0x80000000, 0x7fc01234, 0x3f800000] * 6, dtype=np.uint32).view(np.float32)
    for index in range(300):
        frame.array(f"f{index:03d}", (2, 12), np.float32)[...] = words.reshape(2, 12) + index
    assert _open_descriptors() - before < 5
    assert frame.folder.name.startswith(f"{history_spool.FRAME_PREFIX}{__import__('os').getpid()}-4-")
    opened = history_spool.open_fields(frame.paths())
    assert len(opened) == 300 and _open_descriptors() - before < 5
    for index in (0, 7, 299):
        want = words.reshape(2, 12) + index
        assert opened[f"f{index:03d}"].tobytes() == want.tobytes()
    opened["f007"][0, 0] = -1
    assert frame._arrays["f007"][0, 0] != -1
    assert frame.bytes == 300 * 2 * 12 * 4
    frame.release()
    assert not frame.folder.exists()


def test_frame_map_adopts_a_field_made_elsewhere_and_knows_its_own(tmp_path):
    frame = history_spool.FrameMap(tmp_path, 0)
    own = frame.array("theta", (3, 5), np.float32)
    own[...] = 7
    assert frame.holds("theta", own) and frame.holds("theta", own.view(np.float32))
    other = np.arange(15, dtype=np.float32).reshape(3, 5)
    placed = frame.adopt("t2", other)
    assert not frame.holds("t2", other) and frame.holds("t2", placed)
    assert placed.tobytes() == other.tobytes()
    with pytest.raises(ValueError, match="already holds"):
        frame.array("theta", (3, 5), np.float32)
    # The f000 overlay replaces an assembled field with new words: they go into the same map file.
    sealed = np.full((3, 5), 2.5, np.float32)
    assert frame.adopt("theta", sealed) is own and own.tobytes() == sealed.tobytes()
    assert set(frame.paths()) == {"theta", "t2"}
    with pytest.raises(ValueError, match="replacement"):
        frame.adopt("theta", np.zeros(4, np.float32))
    frame.release()


def test_a_full_map_folder_waits_for_room_and_never_falls_back(tmp_path, monkeypatch):
    calls = []
    real = history_spool._map_file

    def full_once(path, nbytes, *, create):
        if create and not calls:
            calls.append(("refused", nbytes))
            raise history_spool.NoRoom(28, "no room")
        return real(path, nbytes, create=create)
    monkeypatch.setattr(history_spool, "_map_file", full_once)
    waited = []
    frame = history_spool.FrameMap(tmp_path, 1, room=waited.append)
    frame.array("rho", (4, 4), np.float32)
    assert waited == [64] and calls == [("refused", 64)]
    frame.release()
    monkeypatch.setattr(history_spool, "_map_file", lambda *a, **k: (_ for _ in ()).throw(
        history_spool.NoRoom(28, "no room")))
    bare = history_spool.FrameMap(tmp_path, 2)
    with pytest.raises(history_spool.NoRoom):
        bare.array("rho", (4, 4), np.float32)
    bare.release()


def test_a_dead_runs_frame_map_is_swept(tmp_path):
    import subprocess
    import sys
    gone = subprocess.run([sys.executable, "-c", "import os; print(os.getpid())"], capture_output=True, text=True)
    dead = tmp_path / f"{history_spool.FRAME_PREFIX}{int(gone.stdout)}-3-deadbeef"
    dead.mkdir()
    (dead / "theta.raw").write_bytes(b"\0" * 64)
    live = tmp_path / f"{history_spool.FRAME_PREFIX}{__import__('os').getppid()}-3-cafecafe"
    live.mkdir()
    history_spool._SWEPT_FRAME_ROOTS.discard(str(tmp_path))
    history_spool.sweep_dead_frames(tmp_path)
    assert not dead.exists() and live.exists()


def test_failed_write_is_not_published_as_a_payload(tmp_path, monkeypatch):
    monkeypatch.setattr(history_spool.os, "pwrite", lambda *args: 0)
    path = tmp_path / "frame.pkl"
    with pytest.raises(OSError, match="made no progress"):
        history_spool.dump_payload(np.ones(100), path)
    assert not path.exists()

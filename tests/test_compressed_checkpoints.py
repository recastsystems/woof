"""Checkpoints are written compressed, on every core, and read back bit for bit."""

import io
import zipfile

import numpy as np
import pytest

from woof.io import parallel_npz, restart


def _payload():
    rng = np.random.default_rng(7)
    condensate = np.zeros((40, 64, 64), dtype=np.float32)
    condensate[3:9, 10:20, 10:20] = rng.random((6, 10, 10), dtype=np.float32)
    wind = rng.standard_normal((41, 64, 64)).astype(np.float32)
    return {
        "header": np.array('{"t": 1}'), "qv/zero": np.zeros((40, 64, 64), dtype=np.float32), "qr": condensate,
        "w": wind, "part": np.concatenate([np.zeros((30, 64, 64), np.float32), wind[:20]]), "noise": np.frombuffer(rng.bytes(300_000), dtype=np.uint8),
        "nan": np.array([np.nan, -0.0, np.inf, 1e-42], dtype=np.float32), "empty": np.zeros((0, 3), dtype=np.float32),
        "fortran": np.asfortranarray(rng.random((30, 20))), "scalar": np.float64(3.5), "flags": np.array([True, False]),
    }


@pytest.mark.parametrize("workers", (1, 8))
def test_the_arrays_read_back_bit_for_bit(tmp_path, monkeypatch, workers):
    monkeypatch.setattr(parallel_npz, "DEFLATE_PIECE_BYTES", 100_000)  # members of one piece and of several
    payload = _payload()
    path = tmp_path / "c.npz"
    size = parallel_npz.write_compressed_npz(path, payload, workers=workers)
    assert size == path.stat().st_size
    with np.load(path, allow_pickle=False) as back:
        assert list(back.files) == list(payload)
        for name, value in payload.items():
            got, want = back[name], np.asarray(value)
            assert got.dtype == want.dtype and got.shape == want.shape and got.tobytes() == want.tobytes(), name
    with zipfile.ZipFile(path) as archive:
        assert archive.testzip() is None
        method = {info.filename: info.compress_type for info in archive.infolist()}
    # Zeros and condensate go; a member that would hardly shrink is stored and reads back at full speed.
    assert method["qv/zero.npy"] == method["qr.npy"] == method["part.npy"] == zipfile.ZIP_DEFLATED
    assert method["noise.npy"] == method["w.npy"] == zipfile.ZIP_STORED
    stored = io.BytesIO()
    np.savez(stored, **payload)
    assert size < 0.65 * stored.getbuffer().nbytes


def test_only_the_pieces_that_shrink_cost_time(tmp_path, monkeypatch):
    """Winds keep nine tenths of their size and took most of the 43 processor seconds a 2.55 GB checkpoint cost."""
    monkeypatch.setattr(parallel_npz, "DEFLATE_PIECE_BYTES", 64 * 64 * 4)
    packed, deflate = [], parallel_npz._deflate
    monkeypatch.setattr(parallel_npz, "_deflate", lambda parts, last, level=1:
                        (packed.append(memoryview(parts[-1]).nbytes) if level else None, deflate(parts, last, level))[1])
    payload = {name: _payload()[name] for name in ("w", "part")}
    size = parallel_npz.write_compressed_npz(tmp_path / "c.npz", payload, workers=4)
    assert sum(packed) == 30 * 64 * 64 * 4                                          # the zero half of "part" alone
    assert size < payload["w"].nbytes + 20.5 * 64 * 64 * 4
    with np.load(tmp_path / "c.npz") as back:
        assert all(back[name].tobytes() == value.tobytes() for name, value in payload.items())


def test_a_checkpoint_is_compressed_unless_its_bytes_are_compared(tmp_path, monkeypatch):
    for name in ("WOOF_RESTART_ZIP_TOOL", "WOOF_RESTART_COMPRESS"):
        monkeypatch.delenv(name, raising=False)
    from woof import correct_mode

    monkeypatch.setattr(correct_mode, "STRICT", False)
    field = {"qc": np.zeros((50, 100, 100), dtype=np.float32)}
    path = restart._publish_restart_payload(tmp_path / "gpuwmrst_d01.npz", field)
    assert path.stat().st_size < 50_000
    assert not np.load(path)["qc"].any()
    monkeypatch.setattr(correct_mode, "STRICT", True)
    exact = restart._publish_restart_payload(tmp_path / "exact.npz", field)
    assert exact.stat().st_size > 2_000_000
    monkeypatch.setattr(correct_mode, "STRICT", False)
    monkeypatch.setenv("WOOF_RESTART_COMPRESS", "0")
    assert not restart.compresses_checkpoints()


def test_a_failed_piece_fails_the_write(tmp_path, monkeypatch):
    def broken(parts, last, level):
        raise MemoryError("no room")

    monkeypatch.setattr(parallel_npz, "_deflate", broken)
    with pytest.raises(MemoryError):
        parallel_npz.write_compressed_npz(tmp_path / "c.npz", {"a": np.zeros(1000)}, workers=2)

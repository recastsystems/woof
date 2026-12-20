"""Warm-restart carrier reads: parallel block reads and out-of-band sealed arrays give the same payload."""
from __future__ import annotations

import json
import pickle

import numpy as np
import pytest

from woof.hex.mpasphys import moving_v842 as moving


def _payload():
    rng = np.random.default_rng(11)
    return {"schema": moving.SCHEMA, "time_seconds": 900.0, "valid_time": "2026-08-20_18:00:00",
            "a": rng.standard_normal((9, 1100)).astype(np.float32), "b": [rng.integers(0, 9, 3000) for _ in range(3)]}


@pytest.fixture
def small(monkeypatch):
    monkeypatch.setattr(moving._BlockDigests.__init__, "__defaults__", (4096,))


def _seal(tmp_path, monkeypatch, blocks):
    monkeypatch.setenv("WOOF_HEX_CARRIER_BLOCK_DIGESTS", "1" if blocks else "0")
    path = tmp_path / "c.pkl"
    moving._write_sealed(path, _payload(), {})
    monkeypatch.setenv("WOOF_HEX_CARRIER_BLOCK_DIGESTS", "1")
    return path


@pytest.mark.parametrize("blocks", [True, False])
@pytest.mark.parametrize("parallel", ["1", "0"])
def test_parallel_and_sequential_reads_give_the_same_payload(tmp_path, monkeypatch, small, blocks, parallel):
    path = _seal(tmp_path, monkeypatch, blocks)
    monkeypatch.setenv("WOOF_HEX_CARRIER_PARALLEL_READ", parallel)
    assert pickle.dumps(moving.load_carrier(path), protocol=5) == pickle.dumps(_payload(), protocol=5)


@pytest.mark.parametrize("blocks", [True, False])
@pytest.mark.parametrize("change", ["flip", "grow", "shrink"])
def test_parallel_reads_refuse_a_changed_file_before_unpickling(tmp_path, monkeypatch, small, blocks, change):
    path = _seal(tmp_path, monkeypatch, blocks)
    monkeypatch.setenv("WOOF_HEX_CARRIER_PARALLEL_READ", "1")
    raw = bytearray(path.read_bytes())
    receipt = json.loads(path.with_suffix(".pkl.json").read_text())
    if change == "flip":
        raw[len(raw) // 2] ^= 0x10
    elif change == "grow":
        raw += b"\0"
    else:
        raw = raw[:-1]
    path.write_bytes(bytes(raw))
    if change != "flip":
        # Same size as sealed, so the size check alone cannot catch it: read past or short of the sealed end.
        path.with_suffix(".pkl.json").write_text(json.dumps(dict(receipt, bytes=len(raw))))
    called = []
    monkeypatch.setattr(moving.pickle, "loads", lambda *a, **k: called.append(1))
    with pytest.raises(ValueError, match="does not match its sealed receipt"):
        moving.load_carrier(path)
    assert not called


def test_read_parallel_hands_blocks_back_in_order(tmp_path):
    path = tmp_path / "x.bin"
    raw = np.random.default_rng(2).integers(0, 255, 10_001, dtype=np.uint8).tobytes()
    path.write_bytes(raw)
    data, starts = moving._read_parallel(path, len(raw), 1000, "m", lambda start, chunk: (start, bytes(chunk)))
    assert data.tobytes() == raw
    assert [s for s, _ in starts] == list(range(0, 10_001, 1000))
    assert b"".join(c for _, c in starts) == raw


def _big_payload():
    rng = np.random.default_rng(5)
    mesh = rng.standard_normal(40_000)
    return {"schema": moving.SCHEMA, "time_seconds": 900.0, "valid_time": "2026-08-20_18:00:00",
            "origin_time": "2026-08-20_17:45:00", "mesh": mesh, "again": mesh,
            "state": {"u": rng.standard_normal((7, 30_001)).astype(np.float32),
                      "f": np.asfortranarray(rng.standard_normal((300, 70))),
                      "small": np.arange(5, dtype=np.int64), "ro": np.frombuffer(bytes(range(256)) * 512, np.uint8)}}


@pytest.mark.parametrize("parallel", ["1", "0"])
@pytest.mark.parametrize("blocks", ["1", "0"])
def test_out_of_band_carrier_loads_the_same_payload(tmp_path, monkeypatch, parallel, blocks):
    monkeypatch.setenv("WOOF_HEX_CARRIER_BLOCK_DIGESTS", blocks)
    monkeypatch.setenv("WOOF_HEX_CARRIER_PARALLEL_READ", parallel)
    oob, inband = tmp_path / "oob.pkl", tmp_path / "inband.pkl"
    receipt = moving._write_sealed(oob, _big_payload(), {}, out_of_band=True)
    moving._write_sealed(inband, _big_payload(), {})
    sealed = receipt["out_of_band"]
    assert receipt["origin_time"] == "2026-08-20_17:45:00"
    assert len(sealed["buffers"]) == 4  # mesh once (the second reference is memoized), u, f, ro; "small" stays in band
    assert all(offset % 4096 == 0 for offset, _ in sealed["buffers"])
    a, b = moving.load_carrier(oob), moving.load_carrier(inband)
    assert pickle.dumps(a, protocol=5) == pickle.dumps(b, protocol=5) == pickle.dumps(_big_payload(), protocol=5)
    assert a["mesh"] is a["again"]
    assert a["state"]["f"].flags.f_contiguous and a["state"]["u"].flags.c_contiguous
    assert a["state"]["u"].flags.writeable and not a["state"]["ro"].flags.writeable
    a["state"]["u"][0, 0] = 7.0  # its own words: no other array moves
    assert a["mesh"].tobytes() == _big_payload()["mesh"].tobytes()


def test_out_of_band_carrier_is_verified_before_unpickling(tmp_path, monkeypatch):
    path = tmp_path / "oob.pkl"
    receipt = moving._write_sealed(path, _big_payload(), {}, out_of_band=True)
    raw = bytearray(path.read_bytes())
    offset, nbytes = receipt["out_of_band"]["buffers"][1]
    raw[offset + nbytes // 2] ^= 1
    path.write_bytes(bytes(raw))
    called = []
    monkeypatch.setattr(moving.pickle, "loads", lambda *a, **k: called.append(1))
    with pytest.raises(ValueError, match="does not match its sealed receipt"):
        moving.load_carrier(path)
    assert not called


def test_out_of_band_offsets_outside_the_file_are_refused(tmp_path):
    path = tmp_path / "oob.pkl"
    receipt = moving._write_sealed(path, _big_payload(), {}, out_of_band=True)
    sealed = dict(receipt["out_of_band"])
    sealed["buffers"] = [list(b) for b in sealed["buffers"]]
    sealed["buffers"][-1][1] += 1
    with pytest.raises(ValueError, match="outside its bytes"):
        moving._out_of_band_views(np.frombuffer(path.read_bytes(), np.uint8), sealed, path)


def test_checkpoint_writer_and_export_seal_out_of_band_unless_switched_off(monkeypatch):
    import inspect
    from woof.hex.mpasphys import checkpoint_v842
    assert "out_of_band=out_of_band_on()" in inspect.getsource(checkpoint_v842)
    assert "out_of_band=out_of_band_on()" in inspect.getsource(moving.MovingRoute.export)
    monkeypatch.setenv("WOOF_HEX_CARRIER_OUT_OF_BAND", "0")
    assert not moving.out_of_band_on()
    monkeypatch.delenv("WOOF_HEX_CARRIER_OUT_OF_BAND")
    assert moving.out_of_band_on()

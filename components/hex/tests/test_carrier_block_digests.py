"""Sealed carriers: 64 MiB block digests beside the whole-file SHA256, verified on a pool before unpickling."""
from __future__ import annotations

import hashlib
import json
import pickle

import numpy as np
import pytest

from woof.hex.mpasphys import moving_v842 as moving


def _payload():
    rng = np.random.default_rng(5)
    return {"schema": moving.SCHEMA, "time_seconds": 900.0, "valid_time": "2026-08-20_18:00:00",
            "state": {"rho": rng.standard_normal((7, 1000)).astype(np.float32),
                      "u": rng.standard_normal((7, 3000)).astype(np.float32)},
            "scalars": [rng.standard_normal(500).astype(np.float32) for _ in range(4)]}


@pytest.fixture
def small_blocks(monkeypatch):
    monkeypatch.setattr(moving, "SEAL_BLOCK_BYTES", 4096)
    monkeypatch.setattr(moving._BlockDigests.__init__, "__defaults__", (4096,))


def _seal(tmp_path, monkeypatch, on=True):
    monkeypatch.setenv("WOOF_HEX_CARRIER_BLOCK_DIGESTS", "1" if on else "0")
    path = tmp_path / "checkpoint.t00000900.pkl"
    receipt = moving._write_sealed(path, _payload(), {})
    return path, receipt


def _same(a, b):
    assert pickle.dumps(a, protocol=5) == pickle.dumps(b, protocol=5)


def test_block_digests_cover_the_file_in_order(tmp_path, monkeypatch, small_blocks):
    path, receipt = _seal(tmp_path, monkeypatch)
    raw = path.read_bytes()
    assert receipt["sha256"] == hashlib.sha256(raw).hexdigest()
    assert receipt["block_bytes"] == 4096
    assert receipt["block_sha256"] == [hashlib.sha256(raw[s:s + 4096]).hexdigest() for s in range(0, len(raw), 4096)]
    assert len(raw) % 4096  # the last block is short in this payload


def test_block_and_whole_file_reads_give_the_same_payload(tmp_path, monkeypatch, small_blocks):
    path, _ = _seal(tmp_path, monkeypatch)
    blocks = moving.load_carrier(path)
    monkeypatch.setenv("WOOF_HEX_CARRIER_BLOCK_DIGESTS", "0")
    whole = moving.load_carrier(path)
    _same(blocks, whole)
    _same(blocks, _payload())


@pytest.mark.parametrize("where", [0, 4095, 4096, -1])
def test_a_changed_byte_is_refused_before_unpickling(tmp_path, monkeypatch, small_blocks, where):
    path, _ = _seal(tmp_path, monkeypatch)
    raw = bytearray(path.read_bytes())
    raw[where] ^= 0x01
    path.write_bytes(bytes(raw))
    called = []
    monkeypatch.setattr(moving.pickle, "loads", lambda *a, **k: called.append(1))
    with pytest.raises(ValueError, match="does not match its sealed receipt"):
        moving.load_carrier(path)
    assert not called


def test_swapped_blocks_and_a_short_list_are_refused(tmp_path, monkeypatch, small_blocks):
    path, receipt = _seal(tmp_path, monkeypatch)
    sidecar = path.with_suffix(path.suffix + ".json")
    swapped = dict(receipt, block_sha256=[receipt["block_sha256"][1], receipt["block_sha256"][0],
                                          *receipt["block_sha256"][2:]])
    sidecar.write_text(json.dumps(swapped))
    with pytest.raises(ValueError, match="does not match its sealed receipt"):
        moving.load_carrier(path)
    sidecar.write_text(json.dumps(dict(receipt, block_sha256=receipt["block_sha256"][:-1])))
    with pytest.raises(ValueError, match="does not match its sealed receipt"):
        moving.load_carrier(path)


def test_switch_off_seals_and_reads_as_before(tmp_path, monkeypatch, small_blocks):
    path, receipt = _seal(tmp_path, monkeypatch, on=False)
    assert "block_sha256" not in receipt and "block_bytes" not in receipt
    _same(moving.load_carrier(path), _payload())


def test_a_receipt_without_blocks_reads_by_the_whole_file(tmp_path, monkeypatch, small_blocks):
    path, receipt = _seal(tmp_path, monkeypatch)
    sidecar = path.with_suffix(path.suffix + ".json")
    old = {k: v for k, v in receipt.items() if k not in ("block_bytes", "block_sha256")}
    sidecar.write_text(json.dumps(old))
    _same(moving.load_carrier(path), _payload())
    raw = bytearray(path.read_bytes())
    raw[10] ^= 0x01
    path.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="does not match its sealed receipt"):
        moving.load_carrier(path)


def test_block_digests_split_writes_at_any_boundary():
    data = np.random.default_rng(9).integers(0, 255, 10_000, dtype=np.uint8).tobytes()
    blocks = moving._BlockDigests(1000)
    for start, stop in ((0, 1), (1, 999), (999, 2500), (2500, 2500), (2500, 10_000)):
        blocks.update(data[start:stop])
    assert blocks.finish() == [hashlib.sha256(data[s:s + 1000]).hexdigest() for s in range(0, 10_000, 1000)]

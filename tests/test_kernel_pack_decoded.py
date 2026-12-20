"""An .xz kernel pack is decompressed once per pack file, not in every engine process (woof.kernel_pack).

The breakage this holds shut (an ArWen 3 km 2 h run on an RTX 4090, 9 Dec 2026): gpuwm 3.0.13 and 3.0.14
decompressed the four .xz packs, 150 MB of xz, in the kernel pre-warm, the preparation and the forecast runner:
4.2 s of the 5.7 s kernel_aot.Pack() took on one core, three times a run, before the first step.
"""
from __future__ import annotations

import json
import lzma

import pytest

from woof import kernel_pack


def _pack(tmp_path, compiler):
    document = {"schema": kernel_pack.SCHEMA, "compiler": compiler, "entries": []}
    path = tmp_path / "pack.json.xz"
    path.write_bytes(lzma.compress(json.dumps(document).encode("utf-8")))
    return path, document


def test_a_second_read_of_an_xz_pack_decompresses_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv("CUPY_CACHE_DIR", str(tmp_path / "cache"))
    path, document = _pack(tmp_path, {"cupy": "x"})
    assert kernel_pack._load(path) == document
    calls = []
    real = lzma.decompress
    monkeypatch.setattr(lzma, "decompress", lambda data, *a, **k: calls.append(1) or real(data, *a, **k))
    assert kernel_pack._load(path) == document
    assert calls == []          # 3.0.14 decompressed the pack again here
    copies = list((tmp_path / "cache" / kernel_pack.DECODED_SUBDIR).glob("*.json"))
    assert len(copies) == 1 and json.loads(copies[0].read_text(encoding="utf-8")) == document


def test_a_decoded_copy_that_does_not_read_is_dropped_and_the_pack_read_again(tmp_path, monkeypatch):
    monkeypatch.setenv("CUPY_CACHE_DIR", str(tmp_path / "cache"))
    path, document = _pack(tmp_path, {"cupy": "x"})
    kernel_pack._load(path)
    (copy,) = (tmp_path / "cache" / kernel_pack.DECODED_SUBDIR).glob("*.json")
    copy.write_text("{not json", encoding="utf-8")
    assert kernel_pack._load(path) == document
    copy.write_text(json.dumps({"schema": "other"}), encoding="utf-8")
    assert kernel_pack.read(path, {"cupy": "x"}) == []
    assert json.loads(copy.read_text(encoding="utf-8")) == document


def test_a_rewritten_pack_is_not_read_from_the_old_copy(tmp_path, monkeypatch):
    monkeypatch.setenv("CUPY_CACHE_DIR", str(tmp_path / "cache"))
    path, _ = _pack(tmp_path, {"cupy": "x"})
    kernel_pack._load(path)
    newer = {"schema": kernel_pack.SCHEMA, "compiler": {"cupy": "y"}, "entries": []}
    path.write_bytes(lzma.compress(json.dumps(newer).encode("utf-8")) + b"")
    import os
    os.utime(path, ns=(1, 1))
    assert kernel_pack._load(path) == newer

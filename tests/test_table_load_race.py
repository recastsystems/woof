"""A table replaced by another rank with the same bytes while this rank hashes it is not refused as corrupt
(woof.tables._valid_for_load); bytes that hash wrong still are."""
import hashlib
import os

import pytest

from woof import tables


class _Item:
    def __init__(self, path, data, canonical_lf=False):
        self.path = path
        self.bytes = len(data)
        self.sha256 = hashlib.sha256(data).hexdigest()
        self.canonical_lf = canonical_lf


def _install(path, data, tag):
    tmp = path.parent / f"{path.name}.{tag}.tmp"
    tmp.write_bytes(data)
    os.replace(tmp, path)


@pytest.fixture(autouse=True)
def _fresh_cache():
    tables._LOAD_VERIFIED.clear()
    yield
    tables._LOAD_VERIFIED.clear()


def test_same_bytes_replaced_during_hash_is_valid(tmp_path, monkeypatch):
    data = os.urandom(60008)
    path = tmp_path / "fpvs-f64.bin"
    _install(path, data, "a")
    item = _Item(path, data)
    from woof import file_digest
    real = file_digest.sha256_file
    calls = {"n": 0}

    def racing(p, *a, **k):
        calls["n"] += 1
        if calls["n"] == 1:  # another rank installs the same table while this one hashes
            _install(path, data, "b")
        return real(p, *a, **k)

    monkeypatch.setattr(file_digest, "sha256_file", racing)
    assert tables._valid_for_load(item) is True
    assert calls["n"] >= 2


def test_wrong_bytes_still_refused(tmp_path):
    data = os.urandom(60008)
    path = tmp_path / "fpvs-f64.bin"
    _install(path, data, "a")
    item = _Item(path, data)
    _install(path, bytes(60008), "c")
    assert tables._valid_for_load(item) is False


def test_unchanged_valid_file_is_cached(tmp_path):
    data = os.urandom(4096)
    path = tmp_path / "t.bin"
    _install(path, data, "a")
    item = _Item(path, data)
    assert tables._valid_for_load(item) is True
    assert len(tables._LOAD_VERIFIED) == 1

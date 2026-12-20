"""The deferred authority re-read (a streamed member's inputs, re-read beside its forecast) and the box fetch store."""
import os
import threading
import time
from pathlib import Path

import pytest

from woof import authority_digests as A


def _expected(path):
    st = os.stat(path)
    return A._key(path, st), A.hash_file(path)


def test_another_link_to_the_same_object_during_the_reread_is_not_a_change(tmp_path, monkeypatch):
    """The eight-card cycle (11 Dec 2026): other run folders linking the same store object moved its ctime under the
    re-read and failed six finished members. A new link elsewhere leaves the authority's bytes and inode alone."""
    f = tmp_path / "gfs.t00z.pgrb2.0p25.f006"
    f.write_bytes(os.urandom(1 << 20))
    key, digest = _expected(f)
    real_hash = A.hash_file

    def hash_while_linked(path):
        os.link(f, tmp_path / "other-folder-link")          # what fetch_store._place does for another folder
        return real_hash(path)
    monkeypatch.setattr(A, "hash_file", hash_while_linked)
    A._verify(f, key, digest, "test")                       # no refusal


def test_a_rewrite_during_the_reread_is_still_refused(tmp_path, monkeypatch):
    f = tmp_path / "hrrr.t06z.wrfnatf00.grib2"
    f.write_bytes(b"a" * 4096)
    key, digest = _expected(f)
    real_hash = A.hash_file

    def hash_while_rewritten(path):
        out = real_hash(path)
        time.sleep(0.01)
        f.write_bytes(b"b" * 4096)
        return out
    monkeypatch.setattr(A, "hash_file", hash_while_rewritten)
    with pytest.raises(ValueError, match="changed while it was re-read"):
        A._verify(f, key, digest, "test")


def test_a_different_file_moved_onto_the_path_is_refused(tmp_path):
    f = tmp_path / "x.grib2"
    f.write_bytes(b"a" * 4096)
    key, digest = _expected(f)
    other = tmp_path / "y"
    other.write_bytes(b"a" * 4096)
    os.replace(other, f)
    with pytest.raises(ValueError, match="changed after validation"):
        A._verify(f, key, digest, "test")


def test_the_store_does_not_relink_a_folder_that_already_holds_the_object(tmp_path):
    from woof import fetch_store
    slot = tmp_path / "store" / "obj"
    slot.parent.mkdir()
    slot.write_bytes(b"x" * 100)
    dest = tmp_path / "run" / "obj"
    assert fetch_store._place(slot, dest) == "linked"
    before = os.stat(dest).st_ctime_ns
    time.sleep(0.02)
    assert fetch_store._place(slot, dest) == "linked"
    assert os.stat(dest).st_ctime_ns == before and os.path.samefile(slot, dest)

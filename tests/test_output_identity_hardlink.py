"""Another program's hard link to a history file is not a change to it (3.0.16).

A runner that published each wrfout by os.link as soon as it appeared moved the file's change time inside the
engine's hash window, and the member failed at its next history write: "OutputChangedError: Output .../wrfout_d01_
2026-12-12_21_30_00 changed while its receipt was hashed or after writer completion (the address names a file other
than the one the writer validated)" (gpuwm 3.0.14, 5 of 101 runs on one machine, 12 Dec 2026). A link, chmod or a
touch that restores the times changes no byte; a rewrite, truncation, append or replacement still fails by name.
"""
from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path

import pytest

from woof import output_identity

PAYLOAD = bytes(range(256)) * 8192          # 2 MiB: two read blocks


def _during_hash(monkeypatch, path, action):
    """Run ``action`` once, after the first block of ``path`` is read for its receipt."""
    opening = Path.open

    class Reading:
        def __init__(self, stream):
            self.stream, self.fired = stream, False

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return self.stream.__exit__(*args)

        def fileno(self):
            return self.stream.fileno()

        def seek(self, *args):
            return self.stream.seek(*args)

        def read(self, size=-1):
            value = self.stream.read(size)
            if not self.fired:
                self.fired = True
                action()
            return value

    def open_file(candidate, mode="r", *args, **kwargs):
        stream = opening(candidate, mode, *args, **kwargs)
        return Reading(stream) if Path(candidate) == path and mode == "rb" else stream

    monkeypatch.setattr(Path, "open", open_file)


def _frame(tmp_path):
    path = tmp_path / "wrfout_d01_2026-12-12_21_30_00"
    path.write_bytes(PAYLOAD)
    return path.resolve()


def _link(path):
    published = path.parent / "published"
    published.mkdir(exist_ok=True)
    os.link(path, published / (path.name + ".part"))
    os.replace(published / (path.name + ".part"), published / path.name)


@pytest.mark.skipif(not hasattr(os, "link"), reason="hard links are unavailable")
def test_a_hard_link_made_while_the_receipt_is_hashed_does_not_fail_the_run(tmp_path, monkeypatch):
    path = _frame(tmp_path)
    published = output_identity.publication_revision(path)
    _during_hash(monkeypatch, path, lambda: _link(path))
    record = output_identity.completed_file_record(path, published=published)
    assert record.sha256 == hashlib.sha256(PAYLOAD).hexdigest() and record.size == len(PAYLOAD)
    assert os.stat(path).st_nlink == 2
    monkeypatch.undo()
    assert output_identity.file_record(path, completed=record)["sha256"] == record.sha256


@pytest.mark.skipif(not hasattr(os, "link"), reason="hard links are unavailable")
def test_a_hard_link_between_publication_and_hash_does_not_fail_the_run(tmp_path):
    """The record's own failure: the publisher linked the file between the writer's two observations."""
    path = _frame(tmp_path)
    publication = output_identity.PublicationFile(path)
    try:
        current = output_identity._revision(publication.handle)
        _link(path)
        revision = output_identity.publication_revision(path, expected=current)
        _link(path)
        publication.check_validated()
        record = output_identity.completed_file_record(path, published=revision, handle=publication.handle)
    finally:
        publication.close()
    assert record.sha256 == hashlib.sha256(PAYLOAD).hexdigest()


@pytest.mark.parametrize("change", ["chmod", "touch keeping the times"])
def test_metadata_only_changes_during_the_hash_do_not_fail_the_run(tmp_path, monkeypatch, change):
    path = _frame(tmp_path)
    status = path.stat()
    if change == "chmod":
        action = lambda: os.chmod(path, 0o444)
    else:
        action = lambda: os.utime(path, ns=(status.st_atime_ns, status.st_mtime_ns))
    _during_hash(monkeypatch, path, action)
    record = output_identity.completed_file_record(path)
    assert record.sha256 == hashlib.sha256(PAYLOAD).hexdigest()


def test_a_same_length_rewrite_that_restores_the_write_time_is_still_refused(tmp_path, monkeypatch):
    path = _frame(tmp_path)
    status = path.stat()

    def rewrite():
        with open(path, "r+b") as stream:
            stream.write(b"REWRITE!")             # in the block already read
        os.utime(path, ns=(status.st_atime_ns, status.st_mtime_ns))

    _during_hash(monkeypatch, path, rewrite)
    with pytest.raises(output_identity.OutputChangedError, match="changed"):
        output_identity.completed_file_record(path)


@pytest.mark.parametrize("change", ["truncate", "append", "rewrite", "replace"])
def test_a_real_change_during_the_hash_is_still_refused(tmp_path, monkeypatch, change):
    path = _frame(tmp_path)

    def act():
        if change == "truncate":
            os.truncate(path, len(PAYLOAD) // 2)
        elif change == "append":
            with open(path, "ab") as stream:
                stream.write(b"more")
        elif change == "rewrite":
            with open(path, "r+b") as stream:
                stream.write(b"rewritten")
            os.utime(path, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns + 1_000_000_000))
        else:
            replacement = tmp_path / "next"
            replacement.write_bytes(PAYLOAD)
            os.replace(replacement, path)

    _during_hash(monkeypatch, path, act)
    with pytest.raises(output_identity.OutputChangedError, match="changed"):
        output_identity.completed_file_record(path)


def test_a_replacement_after_publication_is_still_refused(tmp_path):
    path = _frame(tmp_path)
    published = output_identity.publication_revision(path)
    replacement = tmp_path / "next"
    replacement.write_bytes(PAYLOAD)
    status = path.stat()
    os.utime(replacement, ns=(status.st_atime_ns, status.st_mtime_ns))
    os.replace(replacement, path)
    with pytest.raises(output_identity.OutputChangedError, match="changed"):
        output_identity.completed_file_record(path, published=published)


@pytest.mark.skipif(not hasattr(os, "link"), reason="hard links are unavailable")
@pytest.mark.parametrize("outsider", ["link", "rewrite keeping the write time"])
def test_after_its_digest_a_published_history_takes_a_link_but_not_a_rewrite(tmp_path, monkeypatch, outsider):
    """The writer's order and the record's race: the file is hashed under its hidden name, checked and renamed, and
    the publisher acts while the engine confirms that the new name holds the file it hashed."""
    temporary = tmp_path / ".wrfout_d01_2026-12-12_21_30_00.tmp"
    temporary.write_bytes(PAYLOAD)
    final = tmp_path / "wrfout_d01_2026-12-12_21_30_00"
    publication = output_identity.PublicationFile(temporary)
    confirm = output_identity.publication_revision

    def outside_then_confirm(path, **kwargs):
        if outsider == "link":
            _link(final)
        else:
            status = final.stat()
            # A kernel stamps the change time in steps of 1 to 10 ms; a rewrite inside the rename's own step has its stamp.
            time.sleep(0.05)
            with open(final, "r+b") as stream:
                stream.write(b"REWRITE!")
            os.utime(final, ns=(status.st_atime_ns, status.st_mtime_ns))
        return confirm(path, **kwargs)

    try:
        proof = output_identity.completed_file_record(temporary, published=publication.written,
                                                      handle=publication.handle)
        bind = getattr(publication, "bind_digest", None)
        if bind is not None:
            bind(proof)
        publication.check_validated()
        os.replace(temporary, final)
        monkeypatch.setattr(output_identity, "publication_revision", outside_then_confirm)
        if outsider == "link":
            assert publication.published(final, allow_missing=True).size == len(PAYLOAD)
        else:
            with pytest.raises(output_identity.OutputChangedError, match="changed"):
                publication.published(final, allow_missing=True)
    finally:
        publication.close()

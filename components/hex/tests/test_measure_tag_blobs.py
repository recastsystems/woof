# SPDX-License-Identifier: Apache-2.0
"""The engine measurement records a seam path absent at a tag only when the tag's tree does not carry it.

THE BREAKAGE THIS PREVENTS (the gpuwm 3.0.17 remeasure, 18 Dec 2026): tools/measure_engine_verdicts.py read each tag
blob from a ``--filter=blob:none`` clone, which fetches the blob from the remote on demand. One fetch, v2.8.7's
woof/core/microphysics.py, failed; the instrument took the failed read for a missing file and wrote the receipt with
that file absent at the tag and the tag disagreeing with its wheel. The tag carries the file, and the same blob read
back at once. A real git repository here; the failing read is a stand-in. Host only.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _instrument():
    spec = importlib.util.spec_from_file_location("_measure_engine_verdicts_blobs",
                                                  ROOT / "tools" / "measure_engine_verdicts.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def repo(tmp_path):
    if shutil.which("git") is None:
        pytest.skip("no git on this host")

    def git(*arguments):
        return subprocess.run(["git", "-C", str(tmp_path), *arguments], check=True, capture_output=True)

    git("init", "-q")
    (tmp_path / "woof").mkdir()
    (tmp_path / "woof" / "a.py").write_bytes(b"a = 1\n")
    git("add", "woof/a.py")
    git("-c", "user.name=t", "-c", "user.email=t@localhost.invalid", "commit", "-q", "-m", "a")
    return tmp_path, git("rev-parse", "HEAD").stdout.decode().strip()


def _failing_reads(module, monkeypatch, failures: int) -> list:
    real, seen = module._git, []

    def git(repo, *arguments, binary=False):
        if arguments[0] == "cat-file" and len(seen) < failures:
            seen.append(arguments)
            raise subprocess.CalledProcessError(128, ["git", *arguments], stderr=b"fatal: could not fetch blob")
        return real(repo, *arguments, binary=binary)

    monkeypatch.setattr(module, "_git", git)
    return seen


def test_a_blob_read_that_fails_once_is_read_again(repo, monkeypatch):
    module = _instrument()
    path, commit = repo
    seen = _failing_reads(module, monkeypatch, failures=1)
    present, absent = module.tag_digests(path, commit, ["woof/a.py", "woof/b.py"])
    assert seen and list(present) == ["woof/a.py"] and absent == ["woof/b.py"]


def test_a_blob_that_cannot_be_read_stops_the_measurement(repo, monkeypatch):
    module = _instrument()
    path, commit = repo
    _failing_reads(module, monkeypatch, failures=99)
    with pytest.raises(SystemExit, match="never recorded absent"):
        module.tag_digests(path, commit, ["woof/a.py"])


def test_a_path_the_tree_does_not_carry_is_absent(repo):
    module = _instrument()
    path, commit = repo
    present, absent = module.tag_digests(path, commit, ["woof/a.py", "docs/mpas-seam.md"])
    assert list(present) == ["woof/a.py"] and absent == ["docs/mpas-seam.md"]

"""Upstream files a port cites outside the fork source manifests are pinned in tools/citation_sources.json, and the
citation check authenticates those citations against the pinned bytes (tools/check_mpas_citations.py).

THE BREAKAGE THIS PREVENTS (hex 0.7.0 rehearsal hand-070k, 27 Nov 2026): the MYNN-EDMF v6.1.1, MYNN-SFC v6.1.0 and
TEMPO v3.2.5 modules and the land state cite upstream files no fork manifest carries; the check read them against
the RRFS fork and reported 4,410 failures, so the release's citation gate could not pass.
"""
import hashlib
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import check_mpas_citations as checker  # noqa: E402
from _layout import package_path  # noqa: E402


def test_every_row_names_its_python_file_and_pins_each_file_by_sha256_and_commit_url():
    rows = checker._citation_source_rows()
    assert rows
    for python, release, files in rows:
        assert package_path(python).is_file(), python   # (WOOF) src/hexcore/... is woof/hex/... when folded
        assert release and files
        for name, pin in files.items():
            assert re.fullmatch(r"[0-9a-f]{64}", pin["sha256"]), name
            assert re.search(r"/[0-9a-f]{40}/", pin["url"]), (name, pin["url"])


def _stage(tmp_path, monkeypatch, text):
    data = text.encode()
    digest = hashlib.sha256(data).hexdigest()
    folder = tmp_path / digest
    folder.mkdir()
    (folder / "module_x.F90").write_bytes(data)
    monkeypatch.setenv("RRFS_CITATION_CACHE", str(tmp_path))
    monkeypatch.setattr(checker, "_citation_source_rows", lambda: (
        ("src/hexcore/mpasphys/rrfs/x_port.py", "upstream X v1 0123456789ab",
         {"src/module_x.F90": {"sha256": digest, "url": "https://example.invalid/" + "0" * 40 + "/src/module_x.F90"}}),))
    checker._authenticated_fork_lines.cache_clear()
    return digest


def test_a_pinned_citation_is_read_from_its_pinned_bytes(tmp_path, monkeypatch):
    _stage(tmp_path, monkeypatch, "line one\nline two\nline three\n")
    port = str(ROOT / "../../woof/hex/mpasphys/rrfs/x_port.py")
    row = checker.declared_fork_window("src/module_x.F90", 2, 3, port)
    assert row["release"] == "upstream X v1 0123456789ab" and row["source_path"] == "src/module_x.F90"
    assert row["window_sha256"] == checker.window_sha256("line two\nline three\n")
    assert checker.declared_fork_window("module_x.F90", 1, 1, port)["source_path"] == "src/module_x.F90"
    with pytest.raises(ValueError, match="has 3 lines, not 2-9"):
        checker.declared_fork_window("src/module_x.F90", 2, 9, port)
    # another module's citation of the same name is not this row's
    assert checker.pinned_source_window("src/module_x.F90", 1, 1, "src/hexcore/other.py") is None
    # a cited path with a folder the row does not carry is not matched by name
    assert checker.pinned_source_window("EDMF/module_x.F90", 1, 1, port) is None


def test_a_pinned_citation_whose_bytes_changed_or_are_absent_is_refused(tmp_path, monkeypatch):
    digest = _stage(tmp_path, monkeypatch, "a\nb\n")
    port = "src/hexcore/mpasphys/rrfs/x_port.py"
    (tmp_path / digest / "module_x.F90").write_text("a\nchanged\n")
    with pytest.raises(ValueError, match="differs from its committed manifest"):
        checker.declared_fork_window("src/module_x.F90", 1, 2, port)
    (tmp_path / digest / "module_x.F90").unlink()
    with pytest.raises(ValueError, match="pinned citation source unavailable"):
        checker.declared_fork_window("src/module_x.F90", 1, 2, port)

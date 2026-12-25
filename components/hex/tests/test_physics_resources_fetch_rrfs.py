"""`woof hex physics-resources fetch --pin-set rrfs-44c0849` stages the RRFS tables (woof hex 0.7.6, 9 Dec 2026).

THE BREAKAGE: the command refused ("no assets for these pin sets"), so an hrrrv5 install could not stage its ~1 GB of
tables before its first forecast held the card."""
from __future__ import annotations

from types import SimpleNamespace

from woof.hex.mpasphys import resources_build as rb
from woof.hex.mpasphys import resources_fetch as rf


def _arguments(tmp_path, pin_set):
    return SimpleNamespace(cache=tmp_path, from_directory=None, pin_set=pin_set, jobs=None)


def _no_rrfs_assets(monkeypatch):
    monkeypatch.setattr(rf, "load_manifest", lambda: ({"assets": [{"pin_sets": ["v8.4.2"]}]}, "d" * 64))


def test_an_rrfs_pin_set_stages_the_rrfs_tables(tmp_path, monkeypatch, capsys):
    _no_rrfs_assets(monkeypatch)
    staged, fetched = [], []
    monkeypatch.setattr(rb, "assemble_rrfs_source", lambda cache, **kw: staged.append(kw["pin_set"]) or {"path": "x"})
    monkeypatch.setattr(rf, "fetch", lambda *a, **kw: fetched.append(kw.get("pin_sets")) or {})
    assert rf.command(_arguments(tmp_path, ["rrfs-44c0849"])) == 0
    assert staged == ["rrfs-44c0849"] and fetched == []


def test_the_default_and_mixed_requests_keep_the_release_fetch(tmp_path, monkeypatch, capsys):
    _no_rrfs_assets(monkeypatch)
    staged, fetched = [], []
    monkeypatch.setattr(rb, "assemble_rrfs_source", lambda cache, **kw: staged.append(kw["pin_set"]) or {"path": "x"})
    monkeypatch.setattr(rf, "fetch", lambda *a, **kw: fetched.append(kw.get("pin_sets")) or {})
    monkeypatch.delenv(rf.FROM_ENV, raising=False)
    # the plain command (the README's install steps) brings the hrrrv5 tables too; 0.7.13 left them to the first forecast
    assert rf.command(_arguments(tmp_path, None)) == 0
    assert fetched == [("v8.4.2",)] and staged == ["rrfs-44c0849"]
    assert rf.command(_arguments(tmp_path, ["v8.4.2", "rrfs"])) == 0
    assert fetched[-1] == ("v8.4.2",) and staged[-1] == "rrfs"
    # an offline folder holds the release files only
    offline = _arguments(tmp_path, None)
    offline.from_directory = tmp_path
    assert rf.command(offline) == 0
    assert fetched[-1] == ("v8.4.2",) and len(staged) == 2

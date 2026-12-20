"""`woof hex version` names the build, not only the version (woof hex 0.7.6, 9 Dec 2026).

THE BREAKAGE: a pre-release build and the published 0.7.6 both reported 0.7.6 with 85 engine files different."""
from __future__ import annotations

import hashlib
import json
from importlib import metadata

from woof.hex import cli


class _Dist:
    def __init__(self, record):
        self.record = record

    def read_text(self, name):
        return self.record if name == "RECORD" else None


def test_two_builds_of_one_version_differ_by_their_record(monkeypatch):
    first = "woof/hex/a.py,sha256=AAA,10\nwoof/hex/b.py,sha256=BBB,20\n"
    second = "woof/hex/a.py,sha256=AAA,10\nwoof/hex/b.py,sha256=CCC,20\n"
    monkeypatch.setattr(metadata, "distribution", lambda name: _Dist(first))
    one = cli.installed_build()
    monkeypatch.setattr(metadata, "distribution", lambda name: _Dist(second))
    two = cli.installed_build()
    assert one["record_sha256"] == hashlib.sha256(first.encode()).hexdigest()
    assert one["record_files"] == 2 and one["record_sha256"] != two["record_sha256"]


def test_version_prints_the_build_and_the_fast_path_knobs(monkeypatch, capsys):
    monkeypatch.setattr(metadata, "distribution", lambda name: _Dist("woof/hex/a.py,sha256=AAA,10\n"))
    assert cli._version(None) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["build"]["record_files"] == 1 and len(shown["build"]["record_sha256"]) == 64
    assert isinstance(shown["fast_path_knobs"], list)

"""(1.2.3) `woof rda` exists only when the recast-woof-rda distribution is installed.

THE BREAKAGE IT PREVENTS: WOOF-RDA is experimental and off by default.  A door registered
unconditionally would change `woof --help` for every install and send `woof rda` into an
ImportError; a door that leaked into COMPONENTS would make the optional package look like part of
recast-woof.  Absent, nothing of the door may show; present, the door forwards every word to
woof_rda.cli.main, as `woof hex` does to its own parser.
"""
from __future__ import annotations

import importlib.machinery
import importlib.util
import sys
import types

import pytest

from woof import components


def _without_rda(monkeypatch):
    real = importlib.util.find_spec

    def find_spec(name, *args, **kwargs):
        if name == "woof_rda" or name.startswith("woof_rda."):
            return None
        return real(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", find_spec)


def _with_fake_rda(monkeypatch, calls):
    pkg = types.ModuleType("woof_rda")
    pkg.__path__ = []
    cli = types.ModuleType("woof_rda.cli")

    def main(argv=None):
        calls.append((sys.argv[0], list(argv or [])))
        return 0

    cli.main = main
    monkeypatch.setitem(sys.modules, "woof_rda", pkg)
    monkeypatch.setitem(sys.modules, "woof_rda.cli", cli)
    real = importlib.util.find_spec

    def find_spec(name, *args, **kwargs):
        if name == "woof_rda":
            return importlib.machinery.ModuleSpec("woof_rda", None)
        return real(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", find_spec)


def test_the_optional_door_is_not_a_component():
    assert "rda" not in components.COMPONENTS
    assert components.OPTIONAL_COMPONENTS["rda"][0] == "woof_rda"


def test_absent_package_leaves_the_doors_as_they_were(monkeypatch):
    _without_rda(monkeypatch)
    assert components.active_components() == components.COMPONENTS
    assert components.dispatch_component(["rda", "--help"]) is None

    from woof.cli import build_parser

    parser = build_parser()
    sub = next(a for a in parser._actions if a.dest == "command")
    assert "rda" not in sub.choices
    assert "rda" not in parser.format_help().split()


def test_installed_package_adds_the_door_and_forwards_every_word(monkeypatch, capsys):
    calls = []
    _with_fake_rda(monkeypatch, calls)
    assert "rda" in components.active_components()
    assert components.dispatch_component(["rda", "run", "--engine", "fast"]) == 0
    assert calls == [("woof rda", ["run", "--engine", "fast"])]
    assert "WOOF-RDA" in capsys.readouterr().err

    from woof.cli import build_parser

    sub = next(a for a in build_parser()._actions if a.dest == "command")
    assert "rda" in sub.choices


@pytest.mark.parametrize("word", ["hex"])
def test_the_hex_door_is_unchanged(word, monkeypatch):
    _without_rda(monkeypatch)
    assert components.active_components()[word] == components.COMPONENTS[word]

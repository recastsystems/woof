# SPDX-License-Identifier: Apache-2.0
"""The real cases the commands list run from a pip install: their folder is made on first use.

``woof sensitivity storm48-real`` ended in a traceback from a pip install: the folder was looked for in a source
tree and under ``WOOF_AD_REAL_CASES`` only, and the script and TOMLs that make it were not in the wheel.  No card
and no download here: the engine's preparation is replaced by one that writes the files it would.
"""
from __future__ import annotations

import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from woof.ad.regional import cases, realcase

ROOT = Path(__file__).resolve().parents[1]


def _fake_make(calls, fail=False):
    def make(name, out_root, geog_root=None, python=sys.executable):
        calls.append((name, Path(out_root)))
        if fail:
            raise subprocess.CalledProcessError(1, ["woof", "go"])
        d = Path(out_root) / name
        d.mkdir(parents=True)
        for f in ("wrfinput_d01", "wrfbdy_d01", "namelist.input"):
            (d / f).write_bytes(b"x")
        return d
    return make


def test_every_real_case_row_has_a_shipped_toml_and_a_maker():
    wanted = {c.wrf for c in cases.CASES.values() if c.wrf}
    assert wanted and wanted <= set(realcase.NAMES)
    for name in realcase.NAMES:
        toml = tomllib.loads((realcase.TOMLS / f"{name}.toml").read_text(encoding="utf-8"))
        assert toml["experiment"]["start_time"].isoformat().startswith("2024-05-21T18")
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    shipped = data["tool"]["setuptools"]["package-data"]["woof.ad.regional"]
    assert "real_cases/*.toml" in shipped


def test_a_missing_folder_is_made_once_in_the_cache(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv(cases.REAL_CASES_ENV, raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    calls = []
    monkeypatch.setattr(realcase, "make", _fake_make(calls))
    d = cases.real_case_folder("storm48")
    assert d == tmp_path / "cache" / "woof" / "ad-real-cases" / "storm48"
    assert "making its WRF-input folder once" in capsys.readouterr().err
    assert cases.real_case_folder("storm48") == d and len(calls) == 1          # found the second time


def test_the_named_root_is_where_it_is_made(tmp_path, monkeypatch):
    monkeypatch.setenv(cases.REAL_CASES_ENV, str(tmp_path / "mine"))
    calls = []
    monkeypatch.setattr(realcase, "make", _fake_make(calls))
    assert cases.real_case_folder("storm48calm") == tmp_path / "mine" / "storm48calm"


def test_a_preparation_that_fails_is_a_sentence_and_exit_2_not_a_traceback(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv(cases.REAL_CASES_ENV, str(tmp_path / "mine"))
    monkeypatch.setattr(realcase, "make", _fake_make([], fail=True))
    with pytest.raises(FileNotFoundError, match="python -m woof.ad.regional.realcase storm48"):
        cases.real_case_folder("storm48")
    from woof.ad import cli
    from woof.ad.regional import door

    def build(*a, **k):
        cases.real_case_folder("storm48")
    monkeypatch.setattr(door, "sensitivity", build)
    import argparse
    p = argparse.ArgumentParser(prog="woof")
    cli.register_cli(p.add_subparsers(dest="command"))
    args = p.parse_args(["sensitivity", "storm48-real", "--steps", "1", "--measure", "thp"])
    monkeypatch.setattr(cli, "_refuse_exact", lambda door: None)
    assert cli.sensitivity_main(args) == 2
    assert "could not be made" in capsys.readouterr().out


def test_without_making_the_folder_is_named_with_the_command_that_makes_it(tmp_path, monkeypatch):
    monkeypatch.setenv(cases.REAL_CASES_ENV, str(tmp_path))
    with pytest.raises(FileNotFoundError, match="woof.ad.regional.realcase storm48"):
        cases.real_case_folder("storm48", make=False)

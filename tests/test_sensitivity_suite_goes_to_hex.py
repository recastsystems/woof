"""``woof sensitivity --suite gfs_v17`` runs the GFS v17 window's gradient, in woof hex.

THE BREAKAGE (3.0.19): the help listed ``--suite gfs_v17 (experimental): the GFS v17 physics step's derivative``,
the parser then asked for the regional adjoint's --steps and --measure, and with every piece present the door
ended in "this door offers no gfs_v17 gradient". The gradient exists as ``woof hex sensitivity --suite gfs_v17``,
so the command hands the words over whole and returns its exit status.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from woof import cli
from woof.ad import cli as ad_cli


def _fake_hex(folder: Path, status: int) -> Path:
    """A ``woof hex`` on PATH that records its words and exits with ``status``."""
    log = folder / "argv.txt"
    if os.name == "nt":
        script = folder / "gpuwm-hex.bat"
        script.write_text(f'@echo %* > "{log}"\r\n@exit /b {status}\r\n', encoding="utf-8")
    else:
        script = folder / "woof hex"
        script.write_text(f'#!/bin/sh\necho "$@" > "{log}"\nexit {status}\n', encoding="utf-8")
        script.chmod(0o755)
    return log


def test_the_suite_runs_in_gpuwm_hex_with_every_word(tmp_path, monkeypatch, capsys):
    log = _fake_hex(tmp_path, 0)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ.get("PATH", ""))
    # No --measure: hex's door takes --metric; the regional adjoint's required options must not stop it first.
    rc = cli._dispatch_argv(["sensitivity", "--suite", "gfs_v17", "--steps", "3", "--metric", "theta_m"])
    assert rc == 0, capsys.readouterr().out
    assert log.read_text(encoding="utf-8").split() == [
        "sensitivity", "--suite", "gfs_v17", "--steps", "3", "--metric", "theta_m"]
    assert "woof hex sensitivity --suite gfs_v17" in capsys.readouterr().out


def test_hex_exit_status_is_the_commands(tmp_path, monkeypatch):
    _fake_hex(tmp_path, 5)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ.get("PATH", ""))
    assert cli._dispatch_argv(["sensitivity", "--suite=gfs_v17"]) == 5


def test_without_gpuwm_hex_it_names_the_install_and_the_command(monkeypatch, capsys):
    monkeypatch.setattr(ad_cli, "hex_sensitivity_command", lambda: None)
    rc = cli._dispatch_argv(["sensitivity", "--suite", "gfs_v17", "--steps", "3"])
    out = capsys.readouterr().out
    assert rc == 2
    assert "pip install recast-woof" in out and "woof hex sensitivity --suite gfs_v17 --steps 3" in out


def test_another_suite_is_named(capsys):
    assert cli._dispatch_argv(["sensitivity", "--suite", "hrrrv5"]) == 2
    assert "gfs_v17 is the one suite" in capsys.readouterr().out


def test_the_regional_door_still_asks_for_its_window(capsys):
    with pytest.raises(SystemExit) as stop:
        cli._dispatch_argv(["sensitivity", "storm32"])
    assert stop.value.code == 2
    assert "--steps" in capsys.readouterr().err

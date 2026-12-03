"""The column store hands woof the rw_soundings this wheel bundles.

THE BREAKAGE THIS PREVENTS (hex 0.6.2 and the 0.7.0 candidate on a stock pip install, no Rust): no wheel carried
rw_soundings and woof found none on its own ladder, so ``woof hex render`` rendered every map (206 at 60 km, 580 at
3 km, 0 failed) and exited 1: "DOOR soundings missing for 2 hour(s): ... RendererUnavailable: the sounding renderer
(rw_soundings) is not built or not found". The wheel now ships it in woof/hex/libexec (setup.py, engine-bridges.json)
and the column store points woof at it through ``$WOOF_SOUNDINGS``. No network, compiler or device.
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
import types

import pytest

from woof.hex import column_store, engines


def _executable(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"#!/bin/sh\n")
    path.chmod(0o755)
    return path


@pytest.fixture
def seen(monkeypatch):
    """A woof.soundings whose writer records the ``$WOOF_SOUNDINGS`` it was called under."""
    calls = []

    def write_columns(frame, out):
        calls.append(os.environ.get("WOOF_SOUNDINGS"))
        path = Path(out) / "d01" / "20261125T120000Z.wcol"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"RWSTORE2")
        return [{"path": str(path), "bytes": 8}]

    module = types.ModuleType("woof.soundings")
    module.write_columns = write_columns
    monkeypatch.setitem(sys.modules, "woof.soundings", module)
    # set-then-delete so the variables the code sets are removed again at teardown
    for name in ("WOOF_SOUNDINGS", "WOOF_HEX_RW_SOUNDINGS", "WOOF_COLUMNS"):
        monkeypatch.setenv(name, "x")
        monkeypatch.delenv(name)
    return calls


def _write(tmp_path):
    return column_store.write([tmp_path / "wrfout_d01_2026-11-25_12_00_00"], tmp_path / "columns",
                              say=lambda *a, **k: None)


@pytest.mark.skipif(os.name != "posix", reason="executable bits are a POSIX notion")
def test_the_column_store_uses_the_wheels_rw_soundings(seen, tmp_path, monkeypatch):
    bundled = _executable(tmp_path / "woof/hex/libexec/rw_soundings")
    monkeypatch.setattr(engines, "bundled_candidate", lambda spec: bundled)
    receipt = _write(tmp_path)
    assert seen == [str(bundled)]
    assert (receipt["files"], receipt["failed"], receipt["writer"]) == (1, [], str(bundled))


def test_an_explicit_writer_still_wins(seen, tmp_path, monkeypatch):
    bundled = _executable(tmp_path / "woof/hex/libexec/rw_soundings")
    monkeypatch.setattr(engines, "bundled_candidate", lambda spec: bundled)
    monkeypatch.setenv("WOOF_SOUNDINGS", "/opt/own/rw_soundings")
    _write(tmp_path)
    assert seen == ["/opt/own/rw_soundings"]
    monkeypatch.delenv("WOOF_SOUNDINGS")
    monkeypatch.setenv("WOOF_HEX_RW_SOUNDINGS", "/opt/hex/rw_soundings")
    (tmp_path / "columns").rename(tmp_path / "columns-1")
    _write(tmp_path)
    assert seen[-1] == "/opt/hex/rw_soundings"


def test_a_checkout_without_the_file_leaves_gpuwms_ladder_alone(seen, tmp_path, monkeypatch):
    monkeypatch.setattr(engines, "bundled_candidate", lambda spec: tmp_path / "absent/rw_soundings")
    receipt = _write(tmp_path)
    assert seen == [None] and receipt["writer"] is None


def test_doctor_and_the_ladder_name_the_writer():
    assert engines.SOUNDINGS in engines.ENGINES
    assert engines.SOUNDINGS.gpuwm_env == "WOOF_SOUNDINGS"
    assert engines.bundled_candidate(engines.SOUNDINGS).name == engines.executable_name("rw_soundings")

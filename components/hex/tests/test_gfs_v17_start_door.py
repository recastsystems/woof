"""The gfs_v17 start door is reached by the gfs_v17 suite only; every other suite's init road is untouched."""
import json
from pathlib import Path

import pytest

from woof.hex import gfs_v17_start, init_physics


def test_only_gfs_v17_takes_the_door(monkeypatch, tmp_path):
    called = []
    monkeypatch.setattr(gfs_v17_start, "prepare_gfs_v17_init",
                        lambda *a, **k: called.append(a) or (Path(a[1]), {"suite": "gfs_v17"}))
    out = init_physics.prepare_forecast_init(tmp_path / "init.nc", tmp_path / "x.physics-init.nc",
                                             {"suite": "gfs_v17", "selectors": {}}, "2024-05-21_00:00:00")
    assert called and out[1] == {"suite": "gfs_v17"}
    assert gfs_v17_start.is_gfs_v17({"suite": "gfs_v17"})
    for other in (None, {"suite": "tempo_edmf"}, {"suite": "mesoscale_reference"}, {}):
        assert not gfs_v17_start.is_gfs_v17(other)


def test_sources_come_from_the_init_receipt(tmp_path):
    pgrb = tmp_path / "products" / "gfs.t00z.pgrb2.0p25.f000"
    sfc = tmp_path / "products" / "gfs.t00z.sfcanl.nc"
    pgrb.parent.mkdir()
    pgrb.write_bytes(b"x"); sfc.write_bytes(b"x")
    (tmp_path / "init-source-receipt.json").write_text(json.dumps({
        "cycle": "2024-05-21_00:00:00",
        "products": [{"file": str(pgrb), "url": "https://example.invalid/p", "index_url": "https://example.invalid/p.idx"},
                     {"file": str(sfc)}]}))
    found = gfs_v17_start.analysis_sources(tmp_path / "init.nc")
    assert found["pgrb"] == pgrb and found["sfcanl"] == sfc and found["cycle"] == "2024-05-21_00:00:00"


def test_refuses_an_init_without_its_analysis(tmp_path):
    with pytest.raises(ValueError, match="init-source-receipt.json"):
        gfs_v17_start.analysis_sources(tmp_path / "init.nc")


def test_the_start_finds_the_decoder_by_the_engine_ladder(monkeypatch, tmp_path):
    """A decoder named by WOOF_MET_INTERMEDIATE is the one the start runs (before, the start read only the woof
    package's own libexec and stopped when woof was a source checkout)."""
    fake = tmp_path / "met_intermediate"
    fake.write_bytes(b"#!/bin/sh\n# usage: met_intermediate --vtable VTABLE --date YYYY-MM-DD_HH:MM:SS\n")
    fake.chmod(0o755)
    monkeypatch.setenv("WOOF_MET_INTERMEDIATE", str(fake))
    assert gfs_v17_start.engine_met_intermediate() == fake.resolve()


def test_the_start_without_a_decoder_says_so(monkeypatch):
    import woof.bridges
    monkeypatch.setattr(woof.bridges, "find_bridge", lambda name: None)
    with pytest.raises(FileNotFoundError, match="met_intermediate decoder"):
        gfs_v17_start.engine_met_intermediate()


def test_a_killed_start_names_its_signal_and_memory(tmp_path):
    """A start ended by SIGKILL (the out-of-memory killer) writes no error line; the failure names the signal instead
    of '(no message)', and a silent exit names its status."""
    import signal
    import subprocess
    import sys

    killed = subprocess.run([sys.executable, "-c", "import os, signal; os.kill(os.getpid(), signal.SIGKILL)"],
                            capture_output=True, text=True)
    assert killed.returncode == -int(signal.SIGKILL)
    text = gfs_v17_start.start_failure_text(killed.returncode, killed.stderr, tmp_path / "x.log")
    assert "SIGKILL" in text and "out of memory" in text and "(no message)" not in text
    silent = gfs_v17_start.start_failure_text(1, "", tmp_path / "x.log")
    assert "exit status 1" in silent and "(no message)" not in silent
    named = gfs_v17_start.start_failure_text(1, "Traceback\n  frame\nValueError: bad sfcanl\n", tmp_path / "x.log")
    assert "exit status 1: ValueError: bad sfcanl" in named

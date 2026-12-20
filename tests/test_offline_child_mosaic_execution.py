"""Check the downscale CLI and compare resident and four-tile mosaic runs.

Set WOOF_MOSAIC_CASE to a directory holding two successive wrfout_d01
files, a gpuwmrst_d01 checkpoint, wrfinput_d02, and a resident child.toml
with Noah mosaic, output and restart enabled. The 240 by 240 child starts
at (25, 25) in the 960 m parent and spans at most one parent interval.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest


def test_downscale_help_carries_the_capability_phrase_on_one_line():
    from woof.downscale import register_cli
    from woof.offline_child import CHILD_MOSAIC_HELP_PHRASE

    root = argparse.ArgumentParser(prog="woof")
    register_cli(root.add_subparsers())
    sub = root._subparsers._group_actions[0].choices["downscale"]
    lines = sub.format_help().splitlines()
    assert any(CHILD_MOSAIC_HELP_PHRASE in line for line in lines)
    assert CHILD_MOSAIC_HELP_PHRASE == "child builds Noah mosaic tiles"


def _compare_fields(left, right):
    import netCDF4

    frames = sorted(left.glob("wrfout_d02*"))
    assert len(frames) >= 2
    assert [f.name for f in frames] == sorted(f.name for f in right.glob("wrfout_d02*"))
    for frame in frames:
        with netCDF4.Dataset(frame) as a, netCDF4.Dataset(right / frame.name) as b:
            assert a.variables.keys() == b.variables.keys()
            for name, var in a.variables.items():
                assert var[:].tobytes() == b[name][:].tobytes(), (frame.name, name)
            print(frame.name, len(a.variables), "identical fields")
    with (np.load(max(left.glob("gpuwmrst_d02*.npz"))) as a,
          np.load(max(right.glob("gpuwmrst_d02*.npz"))) as b):
        assert set(a.files) == set(b.files)
        assert a["fields/mosaic_cat_index"].shape == (3, 240, 240)
        np.testing.assert_allclose(a["fields/landusef2"].sum(axis=0), 1., atol=1e-6)
        for key in a.files:
            if key != "__gpuwm_restart_header__":
                assert a[key].tobytes() == b[key].tobytes(), key
        print(len(a.files) - 1, "identical checkpoint arrays")


@pytest.mark.gpu
@pytest.mark.skipif(not os.environ.get("WOOF_MOSAIC_CASE"),
                    reason="requires archived mosaic parent and child initialization")
def test_mosaic_resident_equals_four_host_tiles(tmp_path):
    case = Path(os.environ["WOOF_MOSAIC_CASE"]).resolve()
    frames = sorted(case.glob("wrfout_d01*"))
    assert len(frames) == 2
    source = (case / "child.toml").read_text()
    assert "[tiles]" not in source
    for mode in ("resident", "tiled"):
        cfg = tmp_path / f"{mode}.toml"
        cfg.write_text(source + ("" if mode == "resident" else """
[tiles]
mode = "on"
store = "host"
tile_nx = 120
tile_ny = 120
nbuffers = 1
"""))
        run = subprocess.run([
            sys.executable, "-m", "woof", "downscale", *frames,
            "--parent-restart", next(case.glob("gpuwmrst_d01*.npz")),
            "--child-config", cfg, "--parent-terrain",
            "--child-surface-from", case / "wrfinput_d02",
            "--i-parent-start", "25", "--j-parent-start", "25", "--ratio", "3",
            "--health-interval-seconds", "4", "--accept-parent-cadence",
            "--render-products", "none", "--out", tmp_path / mode,
        ], capture_output=True, text=True)
        log = run.stdout + run.stderr
        assert run.returncode == 0, log[-3000:]
        assert "child_noah_mosaic" in log
        report = json.loads((tmp_path / mode / "report.json").read_text())
        assert report["child_noah_mosaic"]["mosaic_cat"] == 3
        assert report["child_noah_mosaic"]["processed"] is True
        assert report["tiles"]["streamed_any"] == (mode == "tiled")
        if mode == "tiled":
            domain = report["tiles"]["domains"]["2"]
            assert domain["ntiles"] == 4 and domain["store"] == "host"
    _compare_fields(tmp_path / "resident", tmp_path / "tiled")

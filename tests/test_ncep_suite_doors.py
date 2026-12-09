"""The NCEP suite doors (experimental, opt-in): HiresW product files, the SREF member table, the shipped tables.

Breakage these prevent: the wave-2 products were proven from scripts in a lane tree (hiresw_post.py beside a crate,
tables under tools/), so an install could reach none of them.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest


def test_hiresw_tables_ship_as_package_data():
    from woof.ncep_suite import hiresw

    table = json.loads(hiresw.TABLE.read_text())
    assert table, "hiresw_arw.json is empty"
    profile = json.loads(hiresw.EXTRAS_PROFILE.read_text())
    assert profile.get("fields"), "the extras profile names no field"
    assert hiresw.TABLE.parent.name == "ncep_suite" and hiresw.TABLE.parent.parent.name == "data"


def test_hiresw_post_refuses_a_folder_with_no_frames(tmp_path):
    from woof.ncep_suite import hiresw

    with pytest.raises(SystemExit, match="no wrfout frames"):
        hiresw.main(["post", "--run", str(tmp_path), "--domain", "hi", "--cycle", "2026120112",
                     "--out", str(tmp_path / "out")])


def test_hiresw_frames_are_history_frames_in_time_order(tmp_path):
    from woof.ncep_suite import hiresw

    w = tmp_path / "chain" / "run" / "wrfout"
    w.mkdir(parents=True)
    for name in ("wrfout_d01_2026-12-01_13_00_00", "wrfout_d01_2026-12-01_12_00_00"):
        (w / name).write_bytes(b"")
    (tmp_path / "chain" / "run" / "auxhist3_d01_2026-12-01_12_00_00").write_bytes(b"")
    assert [p.name for p in hiresw.history_frames(tmp_path)] == [
        "wrfout_d01_2026-12-01_12_00_00", "wrfout_d01_2026-12-01_13_00_00"]


def test_hiresw_post_finds_a_go_run_folders_frames_and_grib2(tmp_path):
    """`woof go --grib2` keeps frames in forecast/chain/run/wrfout/ and GRIB2 in forecast/grib2/, beside
    auxhist streams and sidecars: the post reads that layout as `--run <run folder>` gives it."""
    from datetime import datetime

    from woof.ncep_suite import hiresw

    w = tmp_path / "forecast" / "chain" / "run" / "wrfout"
    g = tmp_path / "forecast" / "grib2"
    w.mkdir(parents=True)
    g.mkdir(parents=True)
    for name in ("wrfout_d01_2026-12-01_12_00_00", "auxhist3_d01_2026-12-01_12:00:00",
                 "auxhist3_d01_2026-12-01_12:00:00.json"):
        (w / name).write_bytes(b"")
    (w / "wrfout_d01_2026-12-01_12_00_00.json").write_bytes(b"")
    for kind in ("wrfsfc", "wrfprs"):
        (g / f"{kind}_d01_20261201T120000Z.grib2").write_bytes(b"")
    assert [p.name for p in hiresw.history_frames(tmp_path)] == ["wrfout_d01_2026-12-01_12_00_00"]
    cycle = datetime(2026, 12, 1, 12)
    f = hiresw._frame(tmp_path, cycle, None, cycle)
    assert f["history"] == str(w / "wrfout_d01_2026-12-01_12_00_00")
    assert f["grib2"] == [str(g / "wrfsfc_d01_20261201T120000Z.grib2"), str(g / "wrfprs_d01_20261201T120000Z.grib2")]


def test_hiresw_extras_name_follows_the_frame_hour():
    from datetime import datetime

    from woof.ncep_suite import hiresw

    cycle = datetime(2026, 12, 1, 12)
    assert hiresw._extras_name(Path("wrfout_d01_2026-12-01_12_00_00"), cycle) == "hiresw-extras.t12z.f00.grib2"
    assert hiresw._extras_name(Path("wrfout_d01_2026-12-03_12_00_00"), cycle) == "hiresw-extras.t12z.f48.grib2"


def test_hiresw_rows_name_every_domain():
    from woof.ncep_suite import hiresw

    rows = Path(__file__).resolve().parents[1] / "configs" / "ncep-hiresw"
    for domain in hiresw.DOMAINS:
        assert (rows / f"hiresw_{domain}_arw.toml").is_file(), domain


def test_sref_member_table_is_read():
    from woof.ncep_suite import sref

    t = sref.table()
    assert t["schema"] == "gpuwm-sref-members.v1"
    assert t["cycles_utc"]

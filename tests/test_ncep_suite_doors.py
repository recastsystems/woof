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


# --- the commands (20 Dec 2026 list: the HREF-style maker was advertised, no woof command ran it, and the page's
# example ended in dots; an install did not hold its table or its member reader) ---


def test_href_reads_noaa_members_by_default_and_local_ones_from_their_folder(tmp_path):
    from woof.ncep_suite import href

    sources = json.loads(href.SOURCES.read_text(encoding="utf-8"))
    assert href.TABLE.is_file() and href.members_for(sources) == ["hrrr", "hrrr_lag6", "fv3", "fv3_lag12"]
    assert href.members_for(sources, "hrrr,arw", tmp_path) == ["hrrr", "arw"]
    assert "namnest" in href.members_for(sources, "", tmp_path)
    with pytest.raises(SystemExit, match="--local-root"):
        href.members_for(sources, "hrrr,arw")
    with pytest.raises(SystemExit, match="no member row nam"):
        href.members_for(sources, "nam")


def _fake_program(tmp_path, monkeypatch, seen):
    """rw_href as a function: it records its command line and writes one product file."""
    import subprocess

    from woof.ncep_suite import href

    def program(command, **_):
        seen.append([str(part) for part in command])
        if "--out" not in command:
            return subprocess.CompletedProcess(command, 1, "", "")
        folder = Path(command[command.index("--out") + 1]) / "href.20261208" / "ensprod"
        folder.mkdir(parents=True)
        (folder / "href.t12z.conus.mean.f01.grib2").write_bytes(b"GRIB")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(href, "door", lambda: type("Door", (), {"require": staticmethod(lambda: tmp_path / "rw_href")}))
    monkeypatch.setattr(href.subprocess, "run", program)


def test_the_href_command_reads_members_and_runs_the_program_with_the_packaged_table(tmp_path, monkeypatch, capsys):
    """A member with no files is named and left out; the others go on. One local member row, read from disk."""
    from woof.cli import main
    from woof.ncep_suite import href

    seen, local = [], tmp_path / "hiresw"
    _fake_program(tmp_path, monkeypatch, seen)
    day = local / "hiresw.20261208"
    day.mkdir(parents=True)
    (day / "hiresw.t12z.arw_5km.f01.conus.grib2").write_bytes(b"GRIB" + bytes(60))
    (day / "hiresw.t12z.arw_5km.f01.conus.grib2.idx").write_text(
        "1:0:d=2026120812:REFC:entire atmosphere:1 hour fcst:\n")
    code = main(["href", "--cycle", "2026120812", "--hours", "1-1", "--members", "arw,arw2", "--local-root", str(local),
                 "--out", str(tmp_path / "out")])
    said = capsys.readouterr().out
    assert code == 0 and "member arw: 1 of 1 hours read" in said and "member arw2: 0 of 1 hours read" in said
    command = next(c for c in seen if c[0].endswith("rw_href"))
    assert command[command.index("--table") + 1] == str(href.TABLE) and command[command.index("--slots") + 1] == "arw"
    assert (tmp_path / "out" / "work" / "members" / "arw" / "v01.grib2").is_file()


def test_hiresw_run_sets_the_cycle_in_the_row_and_makes_the_products(tmp_path, monkeypatch):
    import subprocess
    import tomllib

    from woof.ncep_suite import hiresw

    for domain in hiresw.DOMAINS:
        row = tomllib.loads(hiresw.row(domain, "2026120812", 6))
        assert f"{row['experiment']['start_time']:%Y%m%d%H}" == "2026120812" and row["experiment"]["run_seconds"] == 21600.0
        assert row["fetch"]["cycle"] == "2026-12-08T06" and row["fetch"]["hours"] == 6
        assert row["fetch"]["forecast_start_hour"] == 6
    with pytest.raises(SystemExit, match="00, 06, 12 or 18"):
        hiresw.row("hi", "2026120803", 6)
    longer = tomllib.loads(hiresw.row("conus" if "conus" in hiresw.DOMAINS else hiresw.DOMAINS[0], "2026120812", 72))
    assert longer["experiment"]["run_seconds"] == 72 * 3600.0 and longer["fetch"]["hours"] == 72
    ran, posted = [], []
    monkeypatch.setattr(hiresw.subprocess, "run", lambda c, **_: ran.append(c) or subprocess.CompletedProcess(c, 0, "", ""))
    monkeypatch.setattr(hiresw, "post", lambda args: posted.append(args) or 0)
    from woof.cli import main
    assert main(["hiresw", "run", "--domain", "hi", "--cycle", "2026120812", "--hours", "6", "--out", str(tmp_path)]) == 0
    went = [command for command in ran if "go" in command]
    assert len(went) == 1 and "--grib2" in went[0] and posted[0].run == tmp_path / "run-hi-2026120812"
    assert posted[0].out == tmp_path / "hiresw.20261208"


def test_sref_run_writes_each_members_grib2_and_the_grid_212_files(tmp_path, monkeypatch):
    import subprocess

    from woof.ncep_suite import href, sref

    ran, made = [], []

    def program(command, **_):
        ran.append([str(part) for part in command])
        if "go" in command:
            for member in range(2):
                folder = Path(command[command.index("--outdir") + 1]) / "r1" / "run" / "members" / f"member-{member:04d}"
                folder.mkdir(parents=True)
                for hour in range(7):
                    (folder / f"wrfout_d01_2026-12-09_{3 + hour:02d}_00_00").write_bytes(b"")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(sref.subprocess, "run", program)
    monkeypatch.setattr(href, "write_products", lambda **options: made.append(options) or 0)
    from woof.cli import main
    assert main(["sref", "run", "--cycle", "2026120903", "--hours", "6", "--members", "ctl,p1", "--out", str(tmp_path)]) == 0
    ran = [command for command in ran if "woof.cli" in command]
    assert [command[3] for command in ran] == ["go", "export-grib2", "export-grib2"]
    assert ran[2][-1] == str(tmp_path / "sref-arw" / "p1" / "grib2")
    assert made[0]["slots"] == ["arw_ctl", "arw_p1"] and made[0]["hours"] == "3-6" and made[0]["step"] == 3
    assert made[0]["table"].is_file() and "212" in made[0]["extra"]
    text = (tmp_path / "sref_arw_2026120903.toml").read_text(encoding="utf-8")
    assert "run_seconds = 21600.0" in text and "keep_member_files = true" in text


def test_sref_runs_past_ncep_s_87_hours_in_3_h_steps(tmp_path):
    import tomllib

    from woof.ncep_suite import sref

    sref.arw_config("2026120903", tmp_path / "long.toml", ["ctl"], hours=96)
    text = next(tmp_path.glob("*.toml")).read_text(encoding="utf-8")
    assert "run_seconds = 345600.0" in text and "hours = 99" in text
    with pytest.raises(SystemExit, match="3 h steps"):
        sref.arw_config("2026120903", tmp_path / "odd.toml", ["ctl"], hours=7)

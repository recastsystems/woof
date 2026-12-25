"""``mp28_aerosol_source = "analysis"``: fetched by the plain door with its cost said, and stopped early without it.

Before: a GFS run downloaded its whole window and stopped in the preparation, an HRRR cycle older than version 2 was
reported as missing from the archive, no door said what the two fields cost, and the HRRR route refused to write its
namelists for the setting and advised "auto".
"""
import argparse
from pathlib import Path
import re
import socket

import pytest

from woof import source_cli
from woof.cli import main
from woof.config import MP28_AEROSOL_SOURCES
from woof.preparation_assets import (HRRR_AEROSOL_MB_PER_HOUR, analyzed_aerosol_domains, analyzed_aerosol_note,
                                      analyzed_aerosol_refusal)


@pytest.fixture
def no_network(monkeypatch):
    def refuse(*_args, **_kwargs):
        raise AssertionError("the door asked the network before it said that the source has no aerosol")
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket.socket, "connect", refuse)


def _config(tmp_path, source, cycle, *, analysis):
    path = tmp_path / f"{source}.toml"
    assert main(["domain", "--point=39,-98", "--card", "16gb", "--ladder", "12", "--source", source, "--cycle", cycle,
                 "--hours", "3", "--out", str(path)]) == 0
    text = path.read_text(encoding="utf-8")
    if analysis:
        text = re.sub(r"(?m)^mp_physics = \d+$", "mp_physics = 28", text)
        path.write_text(text.replace("[shared]\n", '[shared]\nmp28_aerosol_source = "analysis"\n', 1), encoding="utf-8")
    return path


@pytest.mark.parametrize("source, cycle, words", [
    ("gfs", None, "gfs has none"),
    ("rrfs", None, "rrfs has none"),
    ("hrrr", "2016-08-01T12", "since 2016-08-23T14Z only, and the cycle is 2016-08-01T12Z"),
])
def test_a_source_without_its_own_aerosol_is_one_line(source, cycle, words):
    said = analyzed_aerosol_refusal(source, cycle)
    assert words in said and "\n" not in said
    assert "monthly climatology" in said


@pytest.mark.parametrize("source, cycle", [("hrrr", "2026-01-24T12"), ("hrrr", "latest"), ("hrrr", None),
                                           ("hrrr-native", None), ("rap-native", None)])
def test_a_source_with_its_own_aerosol_is_not_stopped(source, cycle):
    assert analyzed_aerosol_refusal(source, cycle) is None


@pytest.mark.parametrize("source, cycle, words", [
    ("gfs", "2026-01-24T12", "gfs has none"),
    ("hrrr", "2016-08-01T12", "the cycle is 2016-08-01T12Z"),
])
def test_fetch_stops_before_the_network(tmp_path, capsys, no_network, source, cycle, words):
    rc = main(["fetch", "--source", source, "--cycle", cycle, "--hours", "1", "--area", "36,-102,42,-94",
               "--out", str(tmp_path / "in"), "--analyzed-aerosol"])
    err = capsys.readouterr().err
    assert rc != 0
    assert words in err


def test_the_note_names_what_the_pair_adds_per_hour():
    assert HRRR_AEROSOL_MB_PER_HOUR == 59   # 59.5 and 58.5 MB, f00 and f01 of 2026-01-24 12Z
    assert "about 59 MB more to download per forecast hour" in analyzed_aerosol_note("hrrr")
    assert "MB" not in analyzed_aerosol_note("rap-native")


@pytest.mark.usefixtures("_posted_gfs_cycle")
def test_go_says_the_cost_with_hrrr_and_stops_with_gfs(tmp_path, capsys):
    from _staged_geog import staged_geog_tree

    geog = staged_geog_tree(tmp_path / "geog" / "WPS_GEOG")
    said = {}
    for source in ("hrrr", "gfs"):
        for analysis in (False, True):
            folder = tmp_path / f"{source}-{analysis}"
            folder.mkdir()
            config = _config(folder, source, "2026-08-18T06", analysis=analysis)
            capsys.readouterr()
            rc = main(["go", str(config), "--dry-run", "--geog-root", str(geog), "--outdir", str(folder / "out")])
            captured = capsys.readouterr()
            said[source, analysis] = (rc, captured.out + captured.err)
    assert said["hrrr", False][0] == 0 and "own analysis starts it" not in said["hrrr", False][1]
    assert said["hrrr", True][0] == 0 and "about 59 MB more to download per forecast hour" in said["hrrr", True][1]
    assert said["gfs", False][0] == 0
    assert said["gfs", True][0] != 0 and "gfs has none" in said["gfs", True][1]


def test_prep_stops_before_it_reads_a_file(tmp_path):
    (tmp_path / "plain").mkdir()
    config = _config(tmp_path, "gfs", "2026-08-18T06", analysis=True)
    asked = argparse.Namespace(experiment_config=config, source="gfs")
    assert "gfs has none" in source_cli._analyzed_aerosol_refusal(asked)
    assert source_cli._analyzed_aerosol_refusal(argparse.Namespace(experiment_config=config, source="hrrr")) is None
    plain = _config(tmp_path / "plain", "gfs", "2026-08-18T06", analysis=False)
    assert source_cli._analyzed_aerosol_refusal(argparse.Namespace(experiment_config=plain, source="gfs")) is None


@pytest.mark.parametrize("source", MP28_AEROSOL_SOURCES)
def test_the_hrrr_route_files_carry_every_choice(tmp_path, source):
    from test_route_round_trip_fields import _emit, _replay

    exp, paths = _emit(tmp_path, "aerosol", mp28_aerosol_source=source, use_rap_aero_icbc=False)
    run = _replay(paths).root.run
    assert (run.mp28_aerosol_source, run.use_rap_aero_icbc) == (source, False)
    text = Path(paths["namelist_input"]).read_text(encoding="utf-8")
    assert ("mp28_aerosol_source" in text) == (source != "auto")
    assert bool(analyzed_aerosol_domains(_replay(paths))) == (source == "analysis")

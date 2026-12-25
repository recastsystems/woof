"""Where a region starts from, and what drives its edges, when neither is named (woof.hex.regional_door).

THE BREAKAGES THESE PREVENT (0.7.13, 20 Dec 2026): HRRR is the default start of a region. A point in Germany was refused
for leaving HRRR's grid, in a paragraph that named no source to use. A 24 h run was refused on the 20 HRRR cycles a day
that end at 18 h, though the same run with its edges from GFS was planned. A region started from RRFS took its edges from
the 25 km GFS from hour 0, though RRFS posts its own."""
from datetime import datetime

import pytest

from woof.hex import regional_door as door
from woof.hex.cli import build_parser


def plan(tmp_path, *words):
    args = build_parser().parse_args(["regional", "--work-dir", str(tmp_path / "run"), "--fine-dx-m", "3000",
                                      "--radius-km", "200", *words])
    return door.plan(args)


def test_outside_hrrr_a_region_starts_from_gfs_and_says_so(tmp_path, capsys):
    got = plan(tmp_path, "--point=48,8", "--cycle", "2026-12-18T12", "--hours", "12")
    assert (got["source"]["id"], got["cycle"], got["lead_hours"]) == ("gfs", "2026-12-18T12", 0)
    assert got["boundary_source"]["id"] == "gfs"
    assert "HRRR does not cover this region, so GFS gives the start" in capsys.readouterr().err


def test_a_start_between_two_gfs_cycles_is_the_newest_cycles_forecast_hour(tmp_path, capsys):
    got = plan(tmp_path, "--point=48,8", "--cycle", "2026-12-18T13", "--hours", "12")
    assert (got["source"]["id"], got["cycle"], got["lead_hours"]) == ("gfs", "2026-12-18T12", 1)
    assert got["start_time"] == "2026-12-18_13:00:00"
    assert "cycle 2026-12-18T12, forecast hour 1" in capsys.readouterr().err


def test_inside_hrrr_a_region_starts_from_hrrr_and_says_so(tmp_path, capsys):
    got = plan(tmp_path, "--point=35.2,-97.4", "--cycle", "2026-12-18T12", "--hours", "12")
    assert (got["source"]["id"], got["boundary_source"]["id"]) == ("hrrr", "hrrr")
    assert "HRRR, whose grid holds the whole region, gives the start" in capsys.readouterr().err


def test_a_named_source_that_does_not_cover_the_region_is_refused_in_two_sentences(tmp_path):
    with pytest.raises(door.RegionalRefusal) as refusal:
        plan(tmp_path, "--point=48,8", "--cycle", "2026-12-18T12", "--hours", "12", "--source", "hrrr")
    words = str(refusal.value)
    assert "--source gfs" in words and len(words) < 160
    with pytest.raises(door.RegionalRefusal) as refusal:
        plan(tmp_path, "--point=48.5,-97.4", "--cycle", "2026-12-18T12", "--hours", "12", "--source", "hrrr",
             "--radius-km", "600")
    words = str(refusal.value)
    assert "--source gfs" in words and "north side" in words and "1441" not in words


@pytest.mark.parametrize("cycle, hours, edges, issued", [
    ("2026-12-19T13", 24, "gfs", "2026-12-19T12"), ("2026-12-19T12", 48, "hrrr", "2026-12-19T12"),
    ("2026-12-19T12", 60, "gfs", "2026-12-19T12"), ("2026-12-19T05", 18, "hrrr", "2026-12-19T05"),
    ("2026-12-19T05", 19, "gfs", "2026-12-19T00")])
def test_hrrr_edges_go_on_with_gfs_past_hrrrs_last_hour(tmp_path, capsys, cycle, hours, edges, issued):
    got = plan(tmp_path, "--point=35.2,-97.4", "--cycle", cycle, "--hours", str(hours))
    assert got["source"]["id"] == "hrrr" and got["cycle"] == cycle
    assert (got["boundary_source"]["id"], got["boundary_cycle"]) == (edges, issued)
    assert got["split_boundary"] == (edges == "gfs")
    assert ("the edges come from GFS" in capsys.readouterr().err) == (edges == "gfs")


@pytest.mark.parametrize("cycle, hours, edges", [("2026-12-19T12", 12, "rrfs"), ("2026-12-19T12", 84, "rrfs"),
                                                 ("2026-12-19T15", 18, "rrfs"), ("2026-12-19T15", 24, "gfs")])
def test_rrfs_edges_are_its_own_as_far_as_it_posts(tmp_path, cycle, hours, edges):
    got = plan(tmp_path, "--point=35.2,-97.4", "--cycle", cycle, "--hours", str(hours), "--source", "rrfs")
    assert (got["source"]["id"], got["boundary_source"]["id"]) == ("rrfs", edges)


def test_named_edges_are_kept_as_named(tmp_path):
    got = plan(tmp_path, "--point=35.2,-97.4", "--cycle", "2026-12-19T12", "--hours", "12", "--source", "rrfs",
               "--boundary-source", "gfs")
    assert got["boundary_source"]["id"] == "gfs"
    with pytest.raises(door.RegionalRefusal, match="--boundary-source gfs --boundary-cycle 2026-12-19T12"):
        plan(tmp_path, "--point=35.2,-97.4", "--cycle", "2026-12-19T13", "--hours", "24", "--boundary-source", "hrrr")


def test_the_edges_are_a_cycle_that_is_posted_by_now():
    _, hrrr = door.resolve_regional_source("hrrr")
    start = datetime(2026, 12, 19, 13)
    ask = lambda now: door.edges_beyond(hrrr, start, 0, 24, now=now)
    assert ask(datetime(2026, 12, 19, 15)) == ("gfs", "2026-12-19T06")  # 12Z GFS posts at about 15:31Z
    assert ask(datetime(2026, 12, 19, 16)) == ("gfs", "2026-12-19T12")
    assert door.edges_beyond(hrrr, start, 0, 12, now=datetime(2026, 12, 19, 15)) is None


@pytest.mark.parametrize("point, side", [("25.8,-80.2", "Miami"), ("47.6,-122.3", "Seattle")])
def test_a_region_that_hangs_over_hrrrs_edge_keeps_hrrr_inside_it(tmp_path, capsys, point, side):
    """THE BREAKAGE THIS PREVENTS (0.7.13): a 300 km region at Miami or Seattle was refused for the few cells past HRRR's edge,
    and the refusal did not name the row that plans the same region."""
    got = plan(tmp_path, f"--point={point}", "--cycle", "2026-12-18T12", "--hours", "12", "--radius-km", "300")
    assert got["blend_source"] == "hrrr-gfs" and got["cycle"] == "2026-12-18T12", side
    said = capsys.readouterr().err
    assert "HRRR covers the centre of this region but not all of it" in said and "--source hrrr-gfs" in said
    with pytest.raises(door.RegionalRefusal, match=r"Use --source hrrr-gfs \(HRRR inside its grid and GFS outside it"):
        plan(tmp_path, f"--point={point}", "--cycle", "2026-12-18T12", "--hours", "12", "--radius-km", "300", "--source", "hrrr")


def test_between_gfs_cycles_such_a_region_starts_from_gfs(tmp_path, capsys):
    got = plan(tmp_path, "--point=25.8,-80.2", "--cycle", "2026-12-18T13", "--hours", "12", "--radius-km", "300")
    assert (got["source"]["id"], got["cycle"], got["lead_hours"], got["blend_source"]) == ("gfs", "2026-12-18T12", 1, None)
    assert "GFS gives the start" in capsys.readouterr().err

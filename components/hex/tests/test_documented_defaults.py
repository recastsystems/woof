"""The pages that say which physics a plain run takes name what the doors resolve.

THE BREAKAGE THIS PREVENTS (0.7.13 pages): docs/hrrr-like.md called its profiles opt-in where one was the regional
default, docs/physics-suites.md called gfs_v17 experimental and off where it was the plain global default,
docs/global-door.md gave binary64 as the default global state, and the README sized the first run from that state's
memory, so a reader could not tell which suite, precision or start he was getting. Each claim of a default on those
pages is compared here with what ``regional`` and ``global`` plan for a run that names no physics.
"""
import json
import re
from pathlib import Path

import pytest

from woof.hex import global_door
from woof.hex import regional_door
from woof.hex.cli import build_parser

ROOT = Path(__file__).resolve().parents[1]


def _page(name):
    return (ROOT / name).read_text(encoding="utf-8")


def _rules():
    table = json.loads((ROOT / "../../woof/hex/data/profiles/physics-default.v1.json").read_text(encoding="utf-8"))
    fine, coarse = table["rules"]
    assert fine["finest_dx_below_m"] == 10000 and coarse["finest_dx_below_m"] is None
    return fine, coarse


def _region(tmp_path, fine_dx_m):
    return regional_door.plan(build_parser().parse_args([
        "regional", "--point=-5.5,18.5", "--cycle", "2026-10-07T18", "--source", "gfs", "--hours", "6",
        "--fine-dx-m", str(fine_dx_m), "--radius-km", "600", "--background-km", "48",
        "--work-dir", str(tmp_path / f"region-{fine_dx_m}")]))


def _globe(tmp_path, monkeypatch, row):
    monkeypatch.setattr(global_door, "_visible_cards", lambda: [])
    return global_door.plan(build_parser().parse_args([
        "global", "--row", row, "--cycle", "2026-10-11T12", "--work-dir", str(tmp_path / row),
        "--cache-dir", str(tmp_path / "cache"), "--stage", "plan"]))


def test_the_suite_pages_default_table_is_what_a_region_and_a_globe_plan(tmp_path, monkeypatch):
    fine, coarse = _rules()
    text = _page("docs/physics-suites.md")
    rows = dict(re.findall(r"^\| (under 10 km|10 km and coarser) \| (.*) \|$", text, re.M))
    assert f"`{fine['suite']}` in {fine['mode']} mode with the `{fine['profile']}` profile" in rows["under 10 km"]
    assert rows["10 km and coarser"].startswith(f"`{coarse['suite']}`")
    region = _region(tmp_path, 3000)
    assert region["physics"] == {"suite": fine["suite"], "mode": fine["mode"], "profile": fine["profile"]}
    globe = _globe(tmp_path, monkeypatch, "global-60km")
    assert globe["physics"]["suite"] == "gfs_v17"
    assert "a plain global run from a source with a `gfs_v17` start runs `gfs_v17`" in rows["10 km and coarser"]
    # The suite's own row and section say the same, and nothing on the page calls it off by default.
    assert "| `gfs_v17` (the default of `woof hex global`) |" in text
    assert "### `gfs_v17`: GFS v17's physics (the global default)" in text
    assert not re.search(r"`gfs_v17`[^|\n]{0,40}(off by default|opt-in)", text)


def test_the_hrrr_like_page_names_the_regional_default(tmp_path):
    fine, _ = _rules()
    first = _page("docs/hrrr-like.md").split("\n\n")[1]
    assert f"`{fine['profile']}` is the default wherever the finest spacing is under 10 km" in first
    assert "The default remains the unchanged MPAS convection-permitting suite" not in _page("docs/hrrr-like.md")
    assert _region(tmp_path, 3000)["physics"]["profile"] == fine["profile"]


@pytest.mark.parametrize("label, row", [("Globe, 240 km", "global-240km"), ("Globe, 120 km", "global-120km"),
                                        ("Globe, 60 km", "global-60km")])
def test_the_readme_card_table_marks_the_suite_a_plain_globe_runs(tmp_path, monkeypatch, label, row):
    marked = re.findall(rf"^\| {label}, `(\w+)` \(default\) \|", _page("README.md"), re.M)
    assert marked == [_globe(tmp_path, monkeypatch, row)["physics"]["suite"]]
    table = global_door.load_table()
    assert marked == [global_door.plain_run_suite(table, next(r for r in table["rows"] if r["id"] == row))]


@pytest.mark.parametrize("label, fine_dx_m", [("Region, 3 km, radius 200 km", 3000),
                                              ("Region, 937.5 m, radius 100 km", 937.5)])
def test_the_readme_card_table_marks_the_suite_a_plain_region_runs(tmp_path, label, fine_dx_m):
    marked = re.findall(rf"^\| {re.escape(label)}, `(\w+)` \(default\) \|", _page("README.md"), re.M)
    assert marked == [_region(tmp_path, fine_dx_m)["physics"]["suite"]]


def test_the_global_page_gives_the_binary32_state_as_the_default():
    text = _page("docs/global-door.md")
    assert "runs `gfs_v17` with its binary32 state (the default since 0.7.6)" in text
    assert "`WOOF_HEX_FAST_DEFAULT=0` keeps the binary64 column state" in text
    assert not re.search(r"default[^.\n]{0,40}binary64|binary64[^.\n]{0,20}\(the default", text)


def test_the_point_page_says_the_start_carries_its_clouds():
    text = _page("docs/hex-point-hrrr.md")
    assert "Hydrometeors are not carried" not in text and "hour zero has no ice" not in text
    hour_zero = text[text.index("### What hour zero holds"):]
    assert "| `hrrr`, `rrfs` | cloud water, rain, ice, snow and graupel, with their numbers |" in hour_zero


def test_the_coarse_rows_reason_and_the_suites_page_state_mesoscale_references_cost_since_0_4_10():
    """The coarse row and docs/physics-suites.md said mesoscale_reference steps at about 3.3 times
    convection_permitting's cost and waits for the 1.2x speed bar; since 0.4.10 (its YSU columns in one launch) it steps
    as convection_permitting does, so the row's one open condition is a scored coarse case."""
    _, coarse = _rules()
    page = " ".join(_page("docs/physics-suites.md").split())
    for words in (coarse["why"], page):
        assert "3.3x" not in words and "3.3 times" not in words and "speed bar" not in words
        assert "since 0.4.10" in words and "0.33 s" in words and "balloons and stations" in words

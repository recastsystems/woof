"""When no SoilGrids source answers, the refusal says what to do, at every door.

The breakage this prevents (gpuwm 3.0.6, 2026-11-29): a 1 km -> 333 m
downscale over east-central Florida stopped on
``[static.highres] could not download clay_0-5cm_Q0.5_...tif from
maps.isric.org: HTTP 400`` and nothing more, in the terminal and on the
local page.  The refusal's remedy was about this computer's connection
and the command line dropped it anyway; the ways on that need no
SoilGrids (``--parent-terrain``, the 30-arc-second baseline) and the way to
prepare with no network (a copied ``soilgrids_v2`` cache) were said
nowhere.  The 3.0.8 file-server route answers today; these tests hold the
words for the day both ISRIC hosts fail.

Network-free: the fake hosts refuse or cannot be reached.
"""
from __future__ import annotations

import email.message
import json
import urllib.error
from pathlib import Path

import pytest

from woof.static import highres_fetch as hf

FIXTURE = Path(__file__).parent / "data" / "soilgrids_files"


def _bbox():
    footprint = json.loads((FIXTURE / "footprint.json").read_text(
        encoding="utf-8"))
    return hf.FootprintBBox(**footprint["bbox"])


def _http_error(url: str, code: int):
    return urllib.error.HTTPError(url, code, "Bad Request",
                                  email.message.Message(), None)


def _files_503_wcs_400(url, offset, length=None):
    if "maps.isric.org" in url:
        raise _http_error(url, 400)
    raise _http_error(url, 503)


def _unreachable(url, offset, length=None):
    raise urllib.error.URLError(OSError(-3, "Temporary failure in name "
                                            "resolution"))


@pytest.fixture
def no_waits(monkeypatch):
    monkeypatch.setattr(hf, "_sleep", lambda _seconds: None)


@pytest.mark.parametrize("host", [_files_503_wcs_400, _unreachable],
                         ids=["both-refuse", "both-unreachable"])
def test_every_soilgrids_source_failing_names_the_ways_on(tmp_path, host,
                                                          no_waits):
    """Fails before the fix: the remedy was the generic connection advice,
    with no --parent-terrain, no cache folder and no offline route."""
    with pytest.raises(hf.HighresFetchRefusal) as caught:
        hf.fetch_soilgrids(_bbox(), tmp_path, urlopen=host)
    message, remedy = str(caught.value), caught.value.remedy
    assert "files.isric.org" in message and "maps.isric.org" in message
    assert remedy.startswith("remedy: ")
    assert "--parent-terrain" in remedy
    assert str(tmp_path / "soilgrids_v2") in remedy
    assert ".sha256.json" in remedy
    assert "enabled = false in [static.highres]" in remedy
    assert caught.value.folders == (str(tmp_path / "soilgrids_v2"),)


def test_a_copied_cache_prepares_with_no_network(tmp_path):
    """The offline route the remedy names: windows (each with its sidecar)
    in soilgrids_v2 are read from there and no host is asked."""
    bbox = _bbox()
    x0, x1, y0, y1 = hf._soilgrids_window_m(bbox)
    key = f"x{x0:.0f}_{x1:.0f}_y{y0:.0f}_{y1:.0f}"
    cache = tmp_path / "soilgrids_v2"
    cache.mkdir()
    for component in hf.SOILGRIDS_COMPONENTS:
        for depth in hf.SOILGRIDS_DEPTHS:
            path = cache / f"{component}_{depth}_Q0.5_{key}.tif"
            path.write_bytes(b"II*\x00 a window copied from another computer")
            hf.record_local_artifact(path, url=hf.SOILGRIDS_FILES_VRT_URL.format(
                component=component, depth=depth))

    def nobody(url, offset, length=None):
        raise AssertionError(f"asked the network for {url}")

    windows = hf.fetch_soilgrids(bbox, tmp_path, urlopen=nobody)
    assert len(windows) == 15
    assert all(item.cache_hit for item in windows.values())


def test_the_downscale_door_prints_the_refusal_and_its_remedy(
        tmp_path, capsys, monkeypatch, no_waits):
    """Fails before the fix: the command line's refusal boundary printed
    the message alone, so the remedy never reached the terminal or the
    page.  Exit 2, no traceback."""
    from woof import downscale
    from woof.cli import main

    def refused(_args):
        hf.fetch_soilgrids(_bbox(), tmp_path, urlopen=_files_503_wcs_400)
        raise AssertionError("the fake hosts answered")

    monkeypatch.setattr(downscale, "downscale_main", refused)
    status = main(["downscale", str(tmp_path / "parent"),
                   "--point", "28.30,-80.65", "--out",
                   str(tmp_path / "child")])
    err = capsys.readouterr().err
    assert status == 2
    assert "Traceback" not in err
    lines = [line for line in err.splitlines() if line.strip()]
    refusal = next(i for i, line in enumerate(lines)
                   if line.startswith("woof downscale: [static.highres] "
                                      "SoilGrids"))
    assert lines[refusal + 1].startswith("remedy: ")
    assert "--parent-terrain" in lines[refusal + 1]


def test_a_refusal_that_states_its_remedy_is_not_given_a_second(capsys):
    """Only a carried remedy the message lacks is printed, and never the
    class's generic `woof prep` remedy on another door."""
    from woof.cli import _carried_remedy
    from woof.ingest.source_coverage import PreparationRefusal

    assert _carried_remedy(ValueError("plain")) is None
    assert _carried_remedy(PreparationRefusal("no remedy of its own")) is None
    assert _carried_remedy(PreparationRefusal(
        "said\n  remedy: woof setup", remedy="remedy: other")) is None
    assert _carried_remedy(PreparationRefusal(
        "x", remedy="pass --parent-terrain")) == ("remedy: pass "
                                                  "--parent-terrain")


def test_the_local_page_shows_the_remedy_of_a_failed_downscale(tmp_path):
    """Fails before the fix: a page-started downscale's end carried
    ``remedy: None`` whatever the engine said under its refusal."""
    from woof.gui import runs

    jobs = tmp_path / "job"
    jobs.mkdir()
    (jobs / "stderr.log").write_text(
        "woof downscale: woof 3.0.8 -- installed wheel at /somewhere\n"
        "woof downscale: [static.highres] SoilGrids clay 0-5cm Q0.5 for "
        "window x1_2_y3_4: every source refused -- isric-files "
        "(files.isric.org): HTTP 503\n"
        "remedy: neither SoilGrids source named above gave the soil; "
        "`woof downscale ... --parent-terrain` runs the child on its "
        "parent's terrain, land use and soil.\n", encoding="utf-8")
    (jobs / "result.json").write_text(json.dumps({"exit_code": 2}),
                                      encoding="utf-8")
    end = runs.start_end({"job": {"jobs_dir": str(jobs)}}, False)
    assert "[static.highres] SoilGrids" in end["message"]
    assert end["remedy"] is not None and "--parent-terrain" in end["remedy"]
    assert not end["remedy"].lower().startswith("remedy:")
    stopped = runs.start_end({"job": {"jobs_dir": str(jobs)}}, True)
    assert stopped["remedy"] is None
    assert runs.last_remedy("woof x: refused\nsomething else\n") is None

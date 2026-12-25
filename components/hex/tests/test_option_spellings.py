"""Each command reads the word another command uses for the same choice (woof.hex.option_spellings).

THE BREAKAGE THIS PREVENTS: the folder, the place, the spacing and the recentring analysis had a different name on each
command, so a line carried from one to the next stopped at "unrecognized arguments"; and `ensemble` recentred water
additively by default where `recentre` and `regional` take the ratio.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from woof.hex.cli import build_parser, join_negative_coordinates
from woof.hex.option_spellings import own_words


def _parsed(*argv):
    parser = build_parser(argv[0])
    return parser.parse_args(own_words(parser, join_negative_coordinates(argv)))


REGION = ("regional", "--source", "hrrr", "--cycle", "2026-12-07T00", "--radius-km", "150")


@pytest.mark.parametrize("word", ["--work-dir", "--out-dir", "--casedir", "--out", "--output"])
def test_every_folder_word_is_the_regions_work_folder(word):
    assert _parsed(*REGION, "--point", "35.5,-97.5", word, "run").work_dir == Path("run")
    assert _parsed(*REGION, "--point", "35.5,-97.5", f"{word}=run").work_dir == Path("run")


@pytest.mark.parametrize("words", [["--point", "-33.9,151.2"], ["--at", "-33.9,151.2"], ["--at=-33.9,151.2"],
                                   ["--lat", "-33.9", "--lon", "151.2"], ["--lon=151.2", "--lat=-33.9"],
                                   ["--center-lat", "-33.9", "--center-lon", "151.2"]])
def test_every_place_word_is_the_regions_point(words):
    assert _parsed(*REGION, "--work-dir", "run", *words).point == "-33.9,151.2"


@pytest.mark.parametrize("words", [["--fine-dx-m", "3000"], ["--fine-km", "3"], ["--dx-km=3"], ["--resolution-km", "3"]])
def test_every_spacing_word_is_read_in_its_own_unit(words):
    assert float(_parsed(*REGION, "--work-dir", "run", "--point", "1,2", *words).fine_dx_m) == 3000.0
    nest = _parsed("add-nest", "--parent", "p", "--at", "35.5,-97.5", *words) if _owns("add-nest", "--parent") else None
    if nest is not None:
        assert (nest.lat, nest.lon, nest.dx_km) == (35.5, -97.5, 3.0)


def _owns(command, word):
    from woof.hex.option_spellings import leaf
    return word in leaf(build_parser(command), [command])._option_string_actions


def test_a_command_with_a_pair_reads_one_place_word():
    args = _parsed("mesh-rotate", "--grid", "g", "--out-dir", "o", "--point", "-33.9,151.2") if _owns(
        "mesh-rotate", "--grid") else None
    if args is not None:
        assert (args.center_lat, args.center_lon, args.out) == (-33.9, 151.2, Path("o"))


def test_a_command_with_two_outputs_keeps_both_and_reads_the_run_folder():
    args = _parsed("mesh-plan", "--global-mesh", "--at", "35.5,-97.5", "--fine-km", "3", "--out", "plan.json",
                   "--work-dir", "run")
    assert (args.out, args.out_dir) == (Path("plan.json"), Path("run"))
    assert args.point == "35.5,-97.5" and float(args.fine_dx_m) == 3000.0


def test_two_words_deep_commands_are_read_too():
    argv = own_words(build_parser("moving"), ["moving", "template", "--fine-dx-m", "3000", "--work-dir", "t"])
    assert argv == ["moving", "template", "--fine-km=3", "--out-dir", "t"]


def test_the_recentre_doors_share_words_and_default():
    for argv in (["ensemble", "--manifest", "m", "--out", "o"], ["recentre", "--ensemble", "r"],
                 [*REGION, "--point", "1,2", "--work-dir", "w", "--members", "1-3"]):
        name = "recenter_on" if argv[0] == "regional" else "analysis"
        for word in ("--analysis", "--recenter-on"):
            assert getattr(_parsed(*argv, word, "a.nc"), name) == Path("a.nc")
        assert _parsed(*argv, "--analysis", "a.nc").recenter_humidity in (None, "relative")
        for word in ("specific", "additive"):
            assert _parsed(*argv, "--analysis", "a.nc", "--recenter-humidity", word).recenter_humidity == "specific"


def test_a_line_in_the_commands_own_words_is_not_touched():
    lines = (["regional", "--point=35.5,-97.5", "--work-dir", "w", "--forecast-arg=--out", "--fine-dx-m", "3000"],
             ["forecast", "--init", "i.nc", "--out", "o"], ["mesh-plan", "--out", "p.json", "--out-dir", "r"],
             ["store", "run", "--", "x", "--work-dir", "y"], ["--version"], ["regional", "--no-such-option", "3"],
             ["regional", "--lat", "35.5"], ["regional", "--at", "north"])
    for argv in lines[:-1]:
        assert own_words(build_parser(argv[0] if not argv[0].startswith("-") else None), argv) == argv
    # A value that is not a place is handed on under the command's word, so its own message names it.
    assert own_words(build_parser("regional"), lines[-1]) == ["regional", "--point", "north"]

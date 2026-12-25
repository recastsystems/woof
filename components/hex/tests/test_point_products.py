"""The points a run draws a sounding at, how often, and the record of them (woof.hex.point_products).

THE BREAKAGES (0.7.13): a 3-hour run had one sounding, for its start; a region asked for at 41.5 N 75.0 W drew New York
and Philadelphia and not the place asked for; the soundings came after the whole forecast; and the point record named
pictures in a folder the pass had deleted.
"""
import argparse
import json
from pathlib import Path

import pytest

from woof.hex import first_look, point_products, products_door

HOUR = 3600.0


@pytest.mark.parametrize("leads, hours", [
    ([0, 1, 2, 3], 1.0),                       # a 3 h storm run: all four hours, not the start alone
    ([0, 3, 6, 9], 3.0),
    ([0, 0.25, 0.5, 0.75, 1.0, 1.25], 1.0),    # stored every 15 minutes: the whole hours
    ([0, 0.25, 0.5], 0.25),                    # shorter than an hour: every frame
    ([0, 1.5, 3.0], 1.5),
    ([0], 1.0),                                # the first frame alone
    ([5], 5.0),                                # one later hour, drawn while the forecast runs
])
def test_a_sounding_is_drawn_for_every_stored_hour(leads, hours):
    cadence = point_products.cadence_hours([lead * HOUR for lead in leads])
    assert cadence == pytest.approx(hours)
    drawn = [lead for lead in leads if abs(lead - round(lead / cadence) * cadence) < 1e-6]
    assert drawn == ([lead for lead in leads if lead == int(lead)] if hours == 1.0 else leads)


def test_the_hours_between_soundings_can_be_asked_for():
    assert point_products.cadence_hours([0, HOUR, 2 * HOUR], asked=6.0) == 6.0
    parser = argparse.ArgumentParser()
    point_products.add_point_arguments(parser)
    for word in ("0", "-1", "nan", "often"):
        with pytest.raises(SystemExit):
            parser.parse_args([f"--sounding-every-hours={word}"])


@pytest.mark.parametrize("command", [["global"], ["regional"], ["country"], ["forecast"], ["mesh-plan"],
                                     ["moving", "run"], ["moving", "fixed"], ["products"]])
def test_every_run_command_takes_the_points_and_the_hours_between_soundings(command):
    from woof.hex.cli import build_parser

    parser = build_parser()
    for word in command:
        parser = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction)).choices[word]
    options = parser._option_string_actions
    assert {"--points", "--sounding-every-hours"} <= set(options), command
    assert options["--sounding-every-hours"].default is None


def test_a_door_forwards_its_points_to_the_product_stage():
    args = argparse.Namespace(model_label=None, brand=None, view_label=None, points="Here@-33.9,151.2",
                              sounding_every_hours=3.0)
    argv = products_door.label_argv(args) + point_products.requested_argv("-33.9,151.2")
    assert argv == ["--points", "Here@-33.9,151.2", "--sounding-every-hours", "3", "--requested-point=-33.9,151.2"]
    parser = argparse.ArgumentParser()
    products_door.add_products_arguments(parser)
    read = parser.parse_args(argv)
    assert read.points == "Here@-33.9,151.2" and read.sounding_every_hours == 3.0
    assert read.requested_point == (-33.9, 151.2)
    assert point_products.requested_argv(None) == []


def test_the_place_a_region_was_asked_for_comes_before_the_cities():
    # The regional page's own example: a 220 km region about 41.5 N 75.0 W.
    cities = [("Philadelphia", 39.95, -75.17), ("New York", 40.71, -74.01)]
    points = products_door.region_default_points((cities, [], (41.52, -75.03)), (41.5, -75.0))
    assert points == [("Requested point", 41.5, -75.0), ("New York", 40.71, -74.01), ("Philadelphia", 39.95, -75.17)]
    # Not asked for at a point (a drawn shape): the middle of the domain.
    assert products_door.region_default_points((cities, [], (41.52, -75.03)))[0] == ("Domain centre", 41.52, -75.03)
    # Asked for at a listed city: that city, once, under its own name.
    here = products_door.region_default_points((cities, [], (40.7, -74.0)), (40.72, -74.0))
    assert [name for name, _, _ in here] == ["New York", "Philadelphia"]
    many = [(f"City {k}", 41.0 + 0.1 * k, -75.0) for k in range(12)]
    assert len(products_door.region_default_points((many, [], (41.5, -75.0)), (30.0, -75.0))) \
        == products_door.DEFAULT_REGION_POINT_COUNT


def _drawn(raw: Path, slug: str, hours: list[int], meteogram_hours: int) -> dict:
    """What one rw_hex_points call leaves: pictures and profiles under ``raw/<slug>`` and its record."""
    folder = raw / slug
    folder.mkdir(parents=True)
    soundings = []
    for hour in hours:
        stem = f"sounding_{slug}_20261216_{12 + hour:02d}00_f{hour:03d}"
        for suffix in (".png", ".json", ".txt"):
            (folder / (stem + suffix)).write_text(f"{hour}")
        soundings.append({"point": slug, "valid": f"2026-12-16T{12 + hour:02d}:00:00", "lead_hours": float(hour),
                          "png": str(folder / (stem + ".png")), "profile": str(folder / (stem + ".json")),
                          "sharppy": str(folder / (stem + ".txt"))})
    picture = folder / f"meteogram_{slug}_20261216_12.png"
    picture.write_text(f"{meteogram_hours} hours")
    return {"schema": "gpuwm-hex.points/v1", "init": "2026-12-16T12:00:00", "soundings": soundings,
            "meteograms": [{"point": slug, "png": str(picture), "lead_hours": list(range(meteogram_hours))}]}


def test_the_point_record_names_the_files_where_they_are(tmp_path):
    raw, case = tmp_path / "scratch", tmp_path / "case"
    placed, record = point_products.place(raw, case, "2026-12-16_12:00:00", _drawn(raw, "tokyo", [0, 1], 2),
                                          requested=(35.6, 139.7))
    assert placed == ["points/meteogram-tokyo/2026-12-16/meteogram_tokyo_20261216_12.png",
                      "points/sounding-tokyo/2026-12-16/sounding_tokyo_20261216_1200_f000.png",
                      "points/sounding-tokyo/2026-12-16/sounding_tokyo_20261216_1300_f001.png"]
    kept = json.loads((case / "points" / "points.json").read_text())
    assert kept == record
    named = [row[key] for row in kept["soundings"] for key in ("png", "profile", "sharppy")]
    named += [row["png"] for row in kept["meteograms"]]
    assert len(named) == 7 and all((case / "points" / name).is_file() for name in named)
    assert not [path for path in raw.rglob("*") if path.is_file()]
    # The products command given by hand afterwards draws the place the run was asked for.
    assert point_products.requested_point(argparse.Namespace(requested_point=None), case) == (35.6, 139.7)


def test_an_hours_draw_adds_its_hour_and_never_shortens_the_meteogram(tmp_path):
    case, start = tmp_path / "case", "2026-12-16_12:00:00"
    point_products.place(tmp_path / "a", case, start, _drawn(tmp_path / "a", "tokyo", [0], 1), live=True)
    # Hour 2's draw ends before hour 1's.
    point_products.place(tmp_path / "b", case, start, _drawn(tmp_path / "b", "tokyo", [2], 3), live=True)
    placed, record = point_products.place(tmp_path / "c", case, start, _drawn(tmp_path / "c", "tokyo", [1], 2), live=True)
    assert [row["lead_hours"] for row in record["soundings"]] == [0.0, 1.0, 2.0]
    assert [len(row["lead_hours"]) for row in record["meteograms"]] == [3]
    picture = case / "points" / record["meteograms"][0]["png"]
    assert picture.read_text() == "3 hours"
    assert not any("meteogram" in name for name in placed)
    # The pass after the forecast writes the record whole.
    _, last = point_products.place(tmp_path / "d", case, start, _drawn(tmp_path / "d", "tokyo", [0, 1, 2, 3], 4))
    assert len(last["soundings"]) == 4 and picture.read_text() == "4 hours"


def test_a_live_draw_covers_the_hours_so_far_with_its_meteogram(monkeypatch, tmp_path):
    frames = [tmp_path / f"history.2026-12-16_{12 + hour}.00.00.nc" for hour in range(3)]
    environ = {"WOOF_HEX_LIVE_DRAW": "1", point_products.LIVE_POINT_SERIES_ENV: ":".join(map(str, frames))}
    monkeypatch.setattr(point_products.os, "pathsep", ":")
    assert point_products.live_series(frames[2:], environ) == frames[:2]
    assert point_products.live_series(frames[2:], {point_products.LIVE_POINT_SERIES_ENV: str(frames[0])}) == []
    assert first_look.LIVE_POINT_SERIES_ENV == point_products.LIVE_POINT_SERIES_ENV

"""The ensemble's soundings (woof.hex.ensemble_soundings): one mean and one all-member picture per point and hour.

THE BREAKAGE THIS PREVENTS: a hex ensemble left one sounding per member and none of the ensemble.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from woof.hex import ensemble_soundings as es

START = "2026-12-20_18:00:00"


def _frames(tmp_path, members, stamps):
    converted = {}
    for member in members:
        converted[member] = {}
        for stamp in stamps:
            path = tmp_path / "convert" / member / f"wrfout_d01_{stamp.replace(':', '_')}"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"{member} {stamp}")
            converted[member][stamp] = path
    return converted


def _renderer(monkeypatch, seen, fail=False):
    soundings = pytest.importorskip("woof.soundings")

    def render_run(run, *, points, out, modes, domain, interval_minutes, settings, threads):
        if fail:
            raise RuntimeError("sounding renderer exited 1: no pressure")
        frames = sorted(str(path.relative_to(run)).replace("\\", "/") for path in Path(run).rglob("wrfout*"))
        seen.append({"frames": frames, "points": points, "modes": modes, "settings": settings})
        Path(out).mkdir(parents=True, exist_ok=True)
        pictures = [{"png": f"{point['label']}/{mode}-{len(seen)}.png"} for point in points for mode in modes]
        path = Path(out) / "soundings-manifest.json"
        path.write_text(json.dumps({"schema": "x", "pictures": pictures}))
        return path

    monkeypatch.setattr(soundings, "render_run", render_run)


def _area(path, blank_east_of=None):
    np = pytest.importorskip("numpy")
    from netCDF4 import Dataset

    lat, lon = np.meshgrid(43.0 + 0.05 * np.arange(40), -77.0 + 0.05 * np.arange(60), indexing="ij")
    surface = np.full(lat.shape, 1.0e5)
    if blank_east_of is not None:
        surface[lon > blank_east_of] = np.nan
    with Dataset(path, "w") as frame:
        for name, size in (("Time", 1), ("south_north", 40), ("west_east", 60)):
            frame.createDimension(name, size)
        for name, values in (("XLAT", lat), ("XLONG", lon), ("PSFC", surface)):
            frame.createVariable(name, "f4", ("Time", "south_north", "west_east"))[0] = values
    return path


def test_a_place_the_frames_leave_blank_is_left_out(tmp_path):
    """The renderer ends for every point when one has no surface."""
    places = [("Watertown", 43.97, -75.91), ("Utica", 43.10, -75.23), ("Boston", 42.36, -71.06)]
    assert es.points_with_data(_area(tmp_path / "whole.nc"), places) == (places[:2], ["Boston"])
    kept, left = es.points_with_data(_area(tmp_path / "rim.nc", blank_east_of=-75.4), places)
    assert [name for name, _, _ in kept] == ["Watertown"] and left == ["Utica", "Boston"]
    kept, left = es.points_with_data(tmp_path / "rim.nc", places[1:])
    assert kept == [("Region centre", 44.0, -75.5)] and left == ["Utica", "Boston"]


def test_every_block_is_drawn_and_one_manifest_lists_them_all(tmp_path, monkeypatch):
    seen = []
    _renderer(monkeypatch, seen)
    monkeypatch.setattr(es, "points_with_data", lambda frame, points: (list(points), []))
    drawn = es.Soundings(tmp_path / "out", [("Watertown", 43.97, -75.91)], brand="WOOF Hex", start=START)
    for stamps in (["2026-12-20_18:00:00", "2026-12-20_18:30:00"], ["2026-12-20_19:00:00"]):
        converted = _frames(tmp_path, ["mem001", "mem002"], stamps)
        drawn.draw(converted, tmp_path / "scratch")
        assert all(path.is_file() for rows in converted.values() for path in rows.values())      # the maps still read them
    # The layout ArWen's tool reads, whole hours only, both pictures at the point.
    assert seen[0]["frames"] == ["members/mem001/d01/wrfout_d01_2026-12-20_18_00_00",
                                 "members/mem002/d01/wrfout_d01_2026-12-20_18_00_00"]
    assert seen[0]["modes"] == ("mean", "all") and seen[0]["settings"] == {"brand": "WOOF Hex", "init": "2026-12-20T18:00Z"}
    receipt = drawn.finish()
    assert receipt["pictures"] == 4 and receipt["points"] == ["Watertown"] and "failed" not in receipt
    assert len(json.loads((tmp_path / "out" / receipt["manifest"]).read_text())["pictures"]) == 4
    assert not (tmp_path / "scratch" / "soundings").exists()


def test_a_renderer_that_fails_is_named_and_the_maps_go_on(tmp_path, monkeypatch):
    _renderer(monkeypatch, [], fail=True)
    monkeypatch.setattr(es, "points_with_data", lambda frame, points: (list(points), []))
    drawn = es.Soundings(tmp_path / "out", [("A", 1.0, 2.0)], brand="b", start=START)
    drawn.draw(_frames(tmp_path, ["m1"], [START]), tmp_path / "scratch")
    receipt = drawn.finish()
    assert receipt["pictures"] == 0 and "no pressure" in receipt["failed"]
    from woof.hex.ensemble_products import _soundings_words
    assert _soundings_words(receipt).startswith("; soundings stopped after 0: RuntimeError")
    assert _soundings_words({"pictures": 16, "points": ["A"] * 4}) == "; 16 soundings at 4 points"
    assert _soundings_words(None) == ""


def test_the_places_are_the_members_own(tmp_path, monkeypatch):
    from woof.hex import products_door as door

    on, centre = [("Toronto", 43.65, -79.38)], (43.7, -75.6)
    monkeypatch.setattr(door, "mesh_point_check", lambda mesh, points: (on, [("London", 51.5, -0.1, None, 9.0)], centre))
    assert es.points_for(Path("grid.nc")) == [("Domain centre", 43.7, -75.6), *on]                  # a region
    assert es.points_for(Path("grid.nc"), requested=(43.0, -76.0)) == [("Requested point", 43.0, -76.0), *on]
    monkeypatch.setattr(door, "mesh_point_check", lambda mesh, points: (list(points), [], centre))
    assert es.points_for(Path("grid.nc")) == list(door.GLOBAL_POINTS)   # a globe
    assert es.points_for(Path("grid.nc"), "Here@10,20") == [("Here", 10.0, 20.0)]
    # A zoom globe's fine region: its middle, then the cities inside the view, nearest first.
    names = [name for name, _, _ in es.points_for(Path("grid.nc"), window="region:35.5,-97.5,600,600")]
    assert names[:2] == ["Region centre", "Oklahoma City"] and "Tulsa" in names and "Denver" not in names and len(names) <= 8
    assert es.points_for(Path("grid.nc"), window="region:-50,-140,300,300") == [("Region centre", -50.0, -140.0)]
    asked = es.points_for(Path("grid.nc"), window="region:35.5,-98.5,600,600", requested=(35.6, -98.4))
    assert asked[:2] == [("Requested point", 35.6, -98.4), ("Oklahoma City", 35.47, -97.52)]


def test_a_cadence_off_the_hour_draws_every_time():
    assert es.on_the_hour(["2026-12-20_18:30:00", "2026-12-20_18:45:00"]) == ["2026-12-20_18:30:00", "2026-12-20_18:45:00"]

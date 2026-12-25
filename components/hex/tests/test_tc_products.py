# SPDX-License-Identifier: Apache-2.0
"""Tropical-cyclone products from a run's own fields (render-anywhere item 25). No card, no files.

THE BREAKAGE (Fiji, GFS 2026-11-22 06Z, hrrrv5): a closed 999.8 hPa low near 14 S 170 W, and nothing on the product
path named it: no centre, track, minimum pressure, maximum wind or swath.
"""
import json
import math

import numpy as np

from woof.hex import tc_products as tc


def _globe(step=0.5):
    lats = np.arange(-89.75, 90.0, step)
    lons = np.arange(-179.75, 180.0, step)
    lat, lon = np.meshgrid(lats, lons, indexing="ij")
    return lat.ravel(), lon.ravel()


def _vortex(lat, lon, clat, clon, *, depth_hpa, vmax, rmw_km=60.0, cyclonic=True):
    """A Rankine-like vortex: pressure deficit and a tangential wind turning the hemisphere's cyclonic way."""
    p = np.full(lat.shape, 1012.0)
    u = np.zeros(lat.shape)
    v = np.zeros(lat.shape)
    xyz = tc._xyz(lat, lon)
    r = tc._distance_km(xyz, clat, clon)
    p -= depth_hpa * np.exp(-(r / 400.0) ** 2)
    speed = np.where(r < rmw_km, vmax * r / rmw_km, vmax * (rmw_km / np.maximum(r, 1.0)) ** 0.6)
    speed = np.where(r < 900.0, speed, 0.0)
    lat0, lon0 = math.radians(clat), math.radians(clon)
    east = np.array((-math.sin(lon0), math.cos(lon0), 0.0))
    north = np.array((-math.sin(lat0) * math.cos(lon0), -math.sin(lat0) * math.sin(lon0), math.cos(lat0)))
    x, y = xyz @ east, xyz @ north
    rr = np.hypot(x, y)
    turn = (1.0 if clat >= 0 else -1.0) * (1.0 if cyclonic else -1.0)   # anticlockwise is +1
    u = np.where(rr > 0, -turn * speed * y / np.where(rr > 0, rr, 1), 0.0)
    v = np.where(rr > 0, turn * speed * x / np.where(rr > 0, rr, 1), 0.0)
    return p, u, v


def test_a_southern_cyclone_across_180_is_found_with_its_pressure_wind_and_radii():
    lat, lon = _globe()
    p, u, v = _vortex(lat, lon, -14.0, -170.0, depth_hpa=14.0, vmax=30.0)
    found = tc.frame_centres(lat, lon, p, u, v, np.ones(lat.shape, bool))
    assert len(found) == 1
    c = found[0]
    assert abs(c["lat"] + 14.0) <= 0.5 and abs(((c["lon"] + 170.0) + 180) % 360 - 180) <= 0.5
    assert 997.0 < c["mslp_hpa"] < 999.0 and 45 < c["vmax10_kt"] < 60 and c["class"].startswith("tropical storm")
    assert c["wind_radii_km"]["34kt"] > 100 and c["wind_radii_km"]["64kt"] is None
    # the same low turning anticlockwise is not cyclonic in the south: no centre
    p2, u2, v2 = _vortex(lat, lon, -14.0, -170.0, depth_hpa=14.0, vmax=30.0, cyclonic=False)
    assert tc.frame_centres(lat, lon, p2, u2, v2, np.ones(lat.shape, bool)) == []


def test_a_northern_cyclone_and_a_low_on_the_date_line_are_found_any_longitude():
    lat, lon = _globe()
    for clat, clon in ((16.0, 135.0), (-17.5, 179.9), (12.0, -40.0)):
        p, u, v = _vortex(lat, lon, clat, clon, depth_hpa=20.0, vmax=50.0)
        found = tc.frame_centres(lat, lon, p, u, v, np.ones(lat.shape, bool))
        assert len(found) == 1 and abs(found[0]["lat"] - clat) <= 0.5, (clat, clon, found)
        assert found[0]["class"].startswith("tropical cyclone")


def test_tracks_start_in_the_tropics_over_water_and_follow_the_low_anywhere():
    frames = []
    lat, lon = _globe()
    for hour, (clat, clon) in enumerate(((-14.0, -170.0), (-14.4, -170.6), (-14.8, -171.2))):
        p, u, v = _vortex(lat, lon, clat, clon, depth_hpa=10.0 + hour, vmax=20.0 + hour)
        q, a, b = _vortex(lat, lon, -52.0, 20.0, depth_hpa=30.0, vmax=25.0)   # a Southern Ocean low: not tropical
        frames.append((float(hour), tc.frame_centres(lat, lon, np.minimum(p, q), u + a, v + b,
                                                     np.ones(lat.shape, bool))))
    tracks = tc.link_tracks(frames)
    assert len(tracks) == 1 and [f["lead_hours"] for f in tracks[0]] == [0.0, 1.0, 2.0]
    assert tracks[0][-1]["mslp_hpa"] < tracks[0][0]["mslp_hpa"]
    overlays = tc.track_overlays(tracks[0])
    assert len(overlays["lines"][0]["points"]) == 3 and len(overlays["points"]) == 3
    # three fixes 70 km apart share one label (item 56: labels never stand on one another)
    assert overlays["labels"][-1]["text"].startswith("f000-f002 ") and overlays["rings"][0]["radii_km"]
    window = tc.track_window(tracks[0])
    clat, clon, width, height = (float(x) for x in window.split(":", 1)[1].split(","))
    assert abs(clat + 14.4) < 0.3 and abs(((clon + 170.6) + 180) % 360 - 180) < 0.3 and width > 1400


def test_no_low_no_track(tmp_path):
    lat, lon = _globe(1.0)
    flat = np.full(lat.shape, 1013.0)
    assert tc.frame_centres(lat, lon, flat, flat * 0, flat * 0, np.ones(lat.shape, bool)) == []
    out = tc.write_tracks([], tmp_path / "tropical-cyclones.json", start="2026-11-22_06:00:00")
    assert json.loads(out.read_text())["tracks"] == []


def test_hours_a_centre_stays_on_one_cell_are_labelled_together():
    fix = {"lat": -12.3, "lon": -167.1, "mslp_hpa": 1001.7, "vmax10_kt": 30.0, "wind_radii_km": {}}
    track = [dict(fix, lead_hours=0.0), dict(fix, lead_hours=1.0), dict(fix, lead_hours=2.0),
             dict(fix, lat=-12.0, lon=-167.9, lead_hours=3.0)]
    texts = [label["text"] for label in tc.track_overlays(track)["labels"]]
    # the f003 fix is 90 km on, closer than a label is wide on the track view: one label (item 56, "kt kt")
    assert texts == ["f000-f003 1002 hPa 30 kt"]



def _ring(lat0, lon0, radius_km, n=64):
    """Cells on a circle about (lat0, lon0): (lat, lon, tangent-plane x, y) of each."""
    import math
    angles = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    dlat = radius_km / 111.2 * np.sin(angles)
    dlon = radius_km / (111.2 * math.cos(math.radians(lat0))) * np.cos(angles)
    return lat0 + dlat, lon0 + dlon, np.cos(angles), np.sin(angles)


def test_a_trough_open_on_one_side_is_not_a_cyclone_and_a_closed_low_is():
    """render-anywhere item 56 (verify-2, GFS 2026-11-22 12Z): a lee trough west of Luzon passed the ring-MEAN tests
    in every run and was drawn as "Tropical cyclone 3" where the map shows no closed low."""
    import math
    _, _, x, y = _ring(17.0, 119.6, 350.0)
    centre = 1015.9
    closed = centre + 3.0 + 0.3 * np.cos(np.arctan2(y, x))
    assert tc.closed_all_round(x, y, closed, centre)
    # the same mean rise, but the ring falls away to the south-west: open there
    trough = centre + 2.4 + 2.6 * np.cos(np.arctan2(y, x) - math.pi / 4)
    assert float(trough.mean() - centre) >= tc.MIN_DEPRESSION_HPA
    assert not tc.closed_all_round(x, y, trough, centre)
    # flow turning the cyclonic way all round, against a surge on one side only
    whirl = np.full(x.shape, 6.0)
    assert tc.cyclonic_sectors(x, y, whirl) == tc.SECTORS
    surge = 9.0 * np.cos(np.arctan2(y, x))   # mean about zero: half the ring turns each way
    assert tc.cyclonic_sectors(x, y, surge + 3.5) < tc.MIN_CYCLONIC_SECTORS


def test_fixes_close_together_on_the_map_share_one_label_with_one_unit():
    """render-anywhere item 56: the Samoa low's f000 label stood under its f001-f003 one, so the map read
    "f001-f003 997 hPa 32 kt kt"."""
    track = [
        {"lat": -12.40, "lon": -167.40, "lead_hours": 0.0, "mslp_hpa": 996.6, "vmax10_kt": 36.0},
        {"lat": -12.45, "lon": -167.62, "lead_hours": 1.0, "mslp_hpa": 997.4, "vmax10_kt": 32.0},
        {"lat": -12.45, "lon": -167.62, "lead_hours": 2.0, "mslp_hpa": 997.6, "vmax10_kt": 31.0},
        {"lat": -12.45, "lon": -167.62, "lead_hours": 3.0, "mslp_hpa": 997.6, "vmax10_kt": 32.0},
    ]
    labels = tc.track_overlays(track)["labels"]
    assert [label["text"] for label in labels] == ["f000-f003 997 hPa 36 kt"]
    assert all(label["text"].count("kt") == 1 for label in labels)
    # a track that moves further than a label's width between fixes gets one label per stop
    moving = [dict(f, lon=-167.4 + 6.0 * i) for i, f in enumerate(track)]
    texts = [label["text"] for label in tc.track_overlays(moving)["labels"]]
    assert texts[0].startswith("f000 ") and len(texts) >= 2
    spacing = tc.label_spacing_km(moving)
    positions = [(label["lat"], label["lon"]) for label in tc.track_overlays(moving)["labels"]]
    for a, b in zip(positions, positions[1:]):
        d = tc._distance_km(tc._xyz(np.array(a[0]), np.array(a[1]))[None, :], b[0], b[1])[0]
        assert d > spacing


def _frame(path, lat, lon, mslp_hpa, *, zgrid=None, wind=True):
    """A one-level history frame of the fields the finder reads (an ArWen-route frame when zgrid is None)."""
    from netCDF4 import Dataset

    n = lat.size
    with Dataset(path, "w") as d:
        d.createDimension("Time", 1)
        d.createDimension("nCells", n)
        d.createDimension("nVertLevels", 1)
        d.createDimension("nVertLevelsP1", 2)
        for name, value in (("latCell", np.radians(lat)), ("lonCell", np.radians(lon))):
            d.createVariable(name, "f8", ("nCells",))[:] = value
        d.createVariable("theta", "f8", ("Time", "nCells", "nVertLevels"))[:] = np.full((1, n, 1), 300.0)
        d.createVariable("pressure", "f8", ("Time", "nCells", "nVertLevels"))[:] = np.full((1, n, 1), 1.0e5)
        d.createVariable("surface_pressure", "f8", ("Time", "nCells"))[:] = mslp_hpa[None, :] * 100.0
        for name in ("u10", "v10") if wind else ():
            d.createVariable(name, "f8", ("Time", "nCells"))[:] = np.zeros((1, n))
        d.createVariable("xland", "f8", ("Time", "nCells"))[:] = np.full((1, n), 2.0)
        if zgrid is not None:
            d.createVariable("zgrid", "f8", ("nCells", "nVertLevelsP1"))[:] = zgrid


def test_a_frame_without_zgrid_reads_the_terrain_from_the_runs_meta_zgrid(tmp_path):
    """hex 0.7.0 (gfs_v17 60 km front door): cuda-history frames carry no zgrid and the finder stopped on KeyError
    'zgrid', so such a run had no tropical-cyclone product. It reads meta/zgrid.nc beside the frames now."""
    from netCDF4 import Dataset

    lat, lon = _globe(2.0)
    mslp = np.full(lat.shape, 1013.0)
    frame = tmp_path / "cuda-history.2024-05-21_00.00.00.nc"
    _frame(frame, lat, lon, mslp)
    (tmp_path / "meta").mkdir()
    with Dataset(tmp_path / "meta" / "zgrid.nc", "w") as d:
        d.createDimension("nCells", lat.size)
        d.createDimension("nVertLevelsP1", 2)
        d.createVariable("zgrid", "f8", ("nCells", "nVertLevelsP1"))[:] = np.zeros((lat.size, 2))
    fields = tc.read_frame(frame)
    assert fields["mslp_hpa"].shape == lat.shape and np.allclose(fields["mslp_hpa"], 1013.0)
    assert tc.find_tracks([frame]) == []
    (tmp_path / "meta" / "zgrid.nc").unlink()
    try:
        tc.read_frame(frame)
    except KeyError as error:
        assert "meta/zgrid.nc" in str(error)
    else:
        raise AssertionError("a frame with no terrain anywhere must be refused by name")


def test_a_frame_without_10_m_wind_is_not_tracked_and_says_why(tmp_path):
    """The `none` suite (a 1 h 3 km region, 21 Dec 2026) writes no 10 m wind: the products said "tropical cyclones not
    found: KeyError: 'u10'", an error's words for a run that has no wind to find a cyclone by."""
    lat, lon = _globe(2.0)
    frame = tmp_path / "history.2026-12-19_13.00.00.nc"
    _frame(frame, lat, lon, np.full(lat.shape, 1013.0), zgrid=np.zeros((lat.size, 2)), wind=False)
    try:
        tc.read_frame(frame)
    except tc.NotTrackable as error:
        assert str(error) == ("the frames carry no u10, v10, which a cyclone is found by (a run without a surface "
                              "layer writes no 10 m wind)")
    else:
        raise AssertionError("a frame with no 10 m wind is not tracked, by name")

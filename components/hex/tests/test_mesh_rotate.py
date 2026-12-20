"""``woof hex mesh-rotate`` moves a one-cap variable mesh's fine cap to a new centre and refuses any other mesh.

THE BREAKAGE IT PREVENTS (17 Dec 2026): the Hex Direct pipeline called ``woof hex moving --grid ... --center-lat ...
--center-lon ...`` to put its 3 km cap on a box outside its CONUS patch; no woof hex had such a command, so every such
box was refused."""
import math

import numpy as np
import pytest

from woof.hex import mesh_rotate_door as door

R_KM = door.EARTH_RADIUS_M / 1000.0


def _sphere(n=40000):
    """A Fibonacci lattice of n points: (lat, lon) in radians, near-uniform on the sphere."""
    i = np.arange(n) + 0.5
    z = 1.0 - 2.0 * i / n
    return np.arcsin(z), (math.pi * (1.0 + 5 ** 0.5) * i) % (2.0 * math.pi) - math.pi


def _mesh(spacing_of, n=40000, seed=3):
    """Cell centres as dense as a variable mesh's: points kept with probability (finest / spacing)^2."""
    rng = np.random.default_rng(seed)
    lat_all, lon_all = [], []
    kept = 0
    while kept < n:
        z = rng.uniform(-1.0, 1.0, 400000)
        lat, lon = np.arcsin(z), rng.uniform(-math.pi, math.pi, 400000)
        s = spacing_of(lat, lon)
        keep = rng.random(len(s)) < (s.min() / s) ** 2
        lat_all.append(lat[keep]); lon_all.append(lon[keep]); kept += int(keep.sum())
    lat, lon = np.concatenate(lat_all)[:n], np.concatenate(lon_all)[:n]
    return lat, lon, spacing_of(lat, lon) * _scatter(n)


def _distance_km(lat, lon, centre):
    xyz = door._unit(lat, lon)
    c = door._unit(math.radians(centre[0]), math.radians(centre[1]))
    return np.arccos(np.clip(xyz @ c, -1, 1)) * R_KM


def _cap_spacing(distance_km, fine=3000.0, background=48000.0, radius=1050.0, transition=1000.0):
    ramp = np.clip((distance_km - radius) / transition, 0.0, 1.0)
    return fine + (background - fine) * ramp


def _scatter(n, seed=7):
    return 1.0 + 0.08 * (np.random.default_rng(seed).random(n) - 0.5)   # the generator's own +-4 % scatter


def test_one_cap_is_concentric_and_its_centre_is_found():
    centre = (37.0, -91.0)
    lat, lon, spacing = _mesh(lambda la, lo: _cap_spacing(_distance_km(la, lo, centre)))
    cap = door.cap_geometry(lat, lon, spacing)
    assert not cap["uniform"]
    assert cap["ring_ratio"] < door.CONCENTRIC_TOLERANCE
    off = _distance_km(np.radians([cap["centre_deg"][0]]), np.radians([cap["centre_deg"][1]]), centre)[0]
    assert off < 60.0
    assert 900.0 < cap["fine_radius_km"] < 1350.0


def test_a_second_fine_area_is_refused_as_not_one_cap():
    lat, lon, spacing = _mesh(lambda la, lo: np.minimum(
        _cap_spacing(_distance_km(la, lo, (37.0, -91.0))),
        _cap_spacing(_distance_km(la, lo, (48.0, 10.0)), radius=300.0, transition=300.0)))
    cap = door.cap_geometry(lat, lon, spacing, (37.0, -91.0))
    assert cap["ring_ratio"] > door.CONCENTRIC_TOLERANCE


def test_a_uniform_mesh_is_rotatable():
    lat, lon = _sphere(5000)
    cap = door.cap_geometry(lat, lon, np.full(len(lat), 60000.0) * _scatter(len(lat)))
    assert cap["uniform"] and cap["centre_deg"] is None


def test_unit_sphere_areas_are_scaled_to_the_earth():
    hexagon = math.sqrt(3.0) / 2.0 * 3000.0 ** 2               # a 3 km cell's area in m^2
    on_unit = hexagon / door.EARTH_RADIUS_M ** 2
    assert door.cell_spacing_m([on_unit], 1.0)[0] == pytest.approx(3000.0)
    assert door.cell_spacing_m([hexagon], door.EARTH_RADIUS_M)[0] == pytest.approx(3000.0)


def test_point_token():
    assert door._point_token(28.4, -80.6) == "n28.40w080.60"
    assert door._point_token(-33.9, 151.2) == "s33.90e151.20"


def _cells_file(path, lat, lon, spacing):
    from netCDF4 import Dataset
    area = math.sqrt(3.0) / 2.0 * (np.asarray(spacing) / door.EARTH_RADIUS_M) ** 2
    with Dataset(path, "w") as ds:
        ds.sphere_radius = 1.0
        ds.createDimension("nCells", len(lat))
        for name, value in (("latCell", lat), ("lonCell", lon), ("areaCell", area)):
            ds.createVariable(name, "f8", ("nCells",))[:] = value


def test_the_door_refuses_two_caps_before_writing_any_mesh(tmp_path):
    import argparse
    lat, lon, spacing = _mesh(lambda la, lo: np.minimum(
        _cap_spacing(_distance_km(la, lo, (37.0, -91.0))),
        _cap_spacing(_distance_km(la, lo, (-20.0, 130.0)), radius=400.0, transition=300.0)), n=20000)
    grid = tmp_path / "two.grid.nc"
    _cells_file(grid, lat, lon, spacing)
    args = argparse.Namespace(grid=grid, static=None, center_lat=28.4, center_lon=-80.6, out=tmp_path / "out",
                              from_center=None, geog=None, static_exe=None, nominal_dx_m=None, no_static=True,
                              concentric_tolerance=door.CONCENTRIC_TOLERANCE)
    with pytest.raises(door.MeshRotateRefusal, match="not one concentric cap"):
        door.run_mesh_rotate(args)
    assert not list((tmp_path / "out").glob("*.grid.nc"))
    assert '"outcome": "refused"' in (tmp_path / "out" / "mesh-rotate-receipt.json").read_text()


def test_spacing_at_reads_the_nearest_cell(tmp_path):
    lat, lon = _sphere(20000)
    spacing = _cap_spacing(_distance_km(lat, lon, (28.4, -80.6)))
    grid = tmp_path / "cap.grid.nc"
    _cells_file(grid, lat, lon, spacing)
    near = door.spacing_at(grid, 28.4, -80.6)
    assert near["distance_km"] < 150.0
    assert near["spacing_m"] == pytest.approx(3000.0, rel=1e-6)


def test_the_command_is_wired():
    from woof.hex import cli
    with pytest.raises(SystemExit) as stop:
        cli.main(["mesh-rotate", "--help"])
    assert stop.value.code == 0


def test_a_few_stray_fine_cells_far_from_the_cap_are_refused():
    centre = (37.0, -91.0)
    lat, lon, spacing = _mesh(lambda la, lo: _cap_spacing(_distance_km(la, lo, centre)))
    far = _distance_km(lat, lon, (-40.0, 60.0)) < 600.0
    spacing = np.where(far, 3000.0, spacing)
    assert door.cap_geometry(lat, lon, spacing, centre)["ring_ratio"] > door.CONCENTRIC_TOLERANCE


def test_the_generator_spec_beside_the_grid_names_the_centre(tmp_path):
    import json
    grid = tmp_path / "vr_48km_3km.nc"
    spec = {"background_km": 48.0, "regions": [{"shape": {"kind": "cap", "center_deg": [37.0, -91.0], "radius_km": 1050.0},
                                                "spacing_km": 3.0, "transition_km": 1000.0}]}
    (tmp_path / "vr_48km_3km.json").write_text(json.dumps(spec))
    found, path = door.spec_beside(grid)
    assert path == tmp_path / "vr_48km_3km.json"
    assert door.spec_centre(found, path) == (37.0, -91.0)


def test_a_spec_with_two_regions_is_refused(tmp_path):
    spec = {"background_km": 48.0, "regions": [{"shape": {"kind": "cap", "center_deg": [37.0, -91.0]}},
                                                {"shape": {"kind": "polygon"}}]}
    with pytest.raises(door.MeshRotateRefusal, match="2 region"):
        door.spec_centre(spec, tmp_path / "x.json")


def test_the_tolerance_sits_between_the_measured_one_cap_and_two_area_meshes():
    assert 1.51 < door.CONCENTRIC_TOLERANCE < 8.33

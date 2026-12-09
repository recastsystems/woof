"""HRRR's live land surface onto an hrrrv5 start (woof.hex.hrrr_surface_carry): planted cases, no network, no card."""
import math
from pathlib import Path

import numpy as np
import pytest

netCDF4 = pytest.importorskip("netCDF4")

from woof.hex import hrrr_surface_carry as C

HRRR = {"gdt": "30", "nx": "1799", "ny": "1059", "lat1": "21.138123", "lon1": "237.280472", "dx": "3000",
        "dy": "3000", "latin1": "38.5", "latin2": "38.5", "lov": "262.5"}


def test_first_point_is_index_zero_and_far_corner_is_last():
    i, j = C.lambert_ij(np.array([21.138123]), np.array([-122.719528]), HRRR)
    assert abs(i[0]) < 1e-6 and abs(j[0]) < 1e-6
    i, j = C.lambert_ij(np.array([47.842195]), np.array([-60.915728]), HRRR)   # HRRR's published north-east corner
    assert abs(i[0] - 1798) < 0.5 and abs(j[0] - 1058) < 0.5


def _start(path, lats, lons, land, snow):
    with netCDF4.Dataset(path, "w") as d:
        d.createDimension("Time", None)
        d.createDimension("nCells", len(lats))
        for name, vals in (("latCell", np.radians(lats)), ("lonCell", np.radians(lons)), ("landmask", land),
                           ("ivgtyp", np.where(land == 1, 4, 17)), ("shdmin", np.full(len(lats), 5.0))):
            v = d.createVariable(name, "f8" if name.endswith("Cell") or name == "shdmin" else "i4", ("nCells",))
            v[:] = vals
        for name, val in (("vegfra", 40.0), ("canwat", 0.0), ("snowh", 0.01), ("snow", None)):
            v = d.createVariable(name, "f4", ("Time", "nCells"))
            v[0, :] = snow if val is None else np.full(len(lats), val)


def test_carry_land_inside_only(tmp_path, monkeypatch):
    lats = np.array([41.0, 41.0, 41.0, 10.0])          # land, water, land with no snow, outside HRRR's grid
    lons = np.array([-93.0, -93.0, -92.0, -93.0])
    land = np.array([1, 0, 1, 1])
    snow = np.array([5.0, 0.0, 0.0, 5.0])
    init = tmp_path / "init.nc"
    _start(init, lats, lons, land, snow)
    ny, nx = 1059, 1799
    fields = {(2, 0, 0): np.ones((ny, nx)), (2, 0, 4): np.full((ny, nx), 130.0),   # cover above 100 %: bounded
              (2, 0, 13): np.full((ny, nx), 0.2), (0, 1, 11): np.full((ny, nx), 0.05)}
    monkeypatch.setattr(C, "decode", lambda grib, work: (fields, HRRR))
    r = C.carry(init, tmp_path / "x.grib2", work=tmp_path)
    with netCDF4.Dataset(init) as d:
        veg, can, sh = d["vegfra"][0], d["canwat"][0], d["snowh"][0]
    assert list(np.round(veg, 3)) == [100.0, 40.0, 100.0, 40.0]       # water and outside untouched
    assert list(np.round(can, 3)) == [0.2, 0.0, 0.2, 0.0]
    assert list(np.round(sh, 3)) == [0.05, 0.01, 0.0, 0.01]           # no snow water, no depth
    assert r["carried_cells"] == 2 and r["land_cells_outside_hrrr"] == 1
    assert (tmp_path / "init.nc.surface-carry.json").is_file()


def test_wide_cell_takes_footprint_mean_and_table_months_follow(tmp_path, monkeypatch):
    lats = np.array([41.0, 41.0])
    lons = np.array([-93.0, -90.0])
    init = tmp_path / "init.nc"
    _start(init, lats, lons, np.array([1, 1]), np.array([0.0, 0.0]))
    with netCDF4.Dataset(init, "r+") as d:
        d.sphere_radius = 6371229.0                                       # areas in m2, as an Earth-sized mesh says
        d.createDimension("nMonths", 12)
        d.createDimension("StrLen", 64)
        g = d.createVariable("greenfrac", "f4", ("nCells", "nMonths"))
        g[:] = np.full((2, 12), 33.0)
        a = d.createVariable("areaCell", "f8", ("nCells",))
        a[:] = np.array([9.0e6, 30.0e3 ** 2 * np.sqrt(3) / 2])          # a 3 km cell and a 30 km cell (unit: m2)
        t = d.createVariable("initial_time", "S1", ("StrLen",))
        t[:] = netCDF4.stringtochar(np.array(["2022-03-05_16:00:00".ljust(64)], "S64"))[0]
    ny, nx = 1059, 1799
    veg = np.zeros((ny, nx))
    i, j = C.lambert_ij(np.array([41.0]), np.array([-90.0]), HRRR)
    ci, cj = int(round(i[0])), int(round(j[0]))
    veg[cj - 5:cj + 6, ci - 5:ci + 6] = 50.0                              # an 11 x 11 block round the wide cell
    veg[cj, ci] = 10.0                                                    # its own nearest point differs
    fields = {(2, 0, 0): np.ones((ny, nx)), (2, 0, 4): veg}
    monkeypatch.setattr(C, "decode", lambda grib, work: (fields, HRRR))
    r = C.carry(init, tmp_path / "x.grib2", work=tmp_path)
    with netCDF4.Dataset(init) as d:
        v = d["vegfra"][0]
        gf = d["greenfrac"][:]
    assert r["carried_as_footprint_mean"] == 1
    assert 45.0 < v[1] < 50.0                                             # the block's mean, not the single 10 %
    assert r["greenfrac_months_set"] == [2, 3]                            # 5 March sits between February and March
    assert np.allclose(gf[:, 1], v) and np.allclose(gf[:, 2], v) and np.allclose(gf[:, 0], 33.0)


def test_door_applies_only_to_hrrr_on_ruc(tmp_path):
    init = tmp_path / "init.nc"
    assert C.door_carry(init, row_id="gfs", suite="hrrrv5", cycle="2022030516", lead=0) is None
    assert C.door_carry(init, row_id="hrrr", suite="mesoscale_reference", cycle="2022030516", lead=0) is None
    assert C.door_carry(init, row_id="hrrr", suite="hrrrv5", cycle="2022030516", lead=0, word="table") == \
        {"word": "table", "carried": False}


def test_failed_carry_is_loud_not_silent(tmp_path, monkeypatch, capsys):
    def boom(*a, **k):
        raise C.CarryRefusal("no network")
    monkeypatch.setattr(C, "fetch_records", boom)
    out = C.door_carry(tmp_path / "init.nc", row_id="hrrr", suite="hrrrv5", cycle="2022030516", lead=0)
    assert out["carried"] is False and "no network" in out["failed"]
    assert "FALLBACK: HRRR surface carry failed" in capsys.readouterr().err


def _soil_start(path, lats, lons, land, zs):
    _start(path, lats, lons, land, np.zeros(len(lats)))
    with netCDF4.Dataset(path, "r+") as d:
        d.createDimension("nSoilLevels", len(zs))
        for name, val in (("zs", None), ("smois", 0.30), ("tslb", 280.0)):
            v = d.createVariable(name, "f4", ("Time", "nCells", "nSoilLevels"))
            v[0] = np.tile(np.asarray(zs, "f4"), (len(lats), 1)) if val is None else np.full((len(lats), len(zs)), val)
        for name, val in (("skintemp", 285.0), ("snowc", 0.0)):
            v = d.createVariable(name, "f4", ("Time", "nCells"))
            v[0] = np.full(len(lats), val)


def _rrfs_fields(snow):
    ny, nx = 1059, 1799
    f = {(2, 0, 0): np.ones((ny, nx)), (2, 0, 4): np.full((ny, nx), 12.0), (2, 0, 13): np.full((ny, nx), 0.1),
         (0, 1, 13): np.full((ny, nx), snow), (0, 1, 11): np.full((ny, nx), 0.02), (0, 0, 0): np.full((ny, nx), 290.0)}
    for k, z in enumerate(C.RRFS_DEPTHS_M):
        f[(2, 0, 192, z)] = np.full((ny, nx), 0.10 + 0.01 * k)
        f[(2, 0, 2, z)] = np.full((ny, nx), 270.0 + k)
    return f


def test_rrfs_land_level_for_level_on_land_inside_only(tmp_path, monkeypatch):
    lats = np.array([41.0, 41.0, 10.0])                  # land, water, land outside the grid
    lons = np.array([-93.0, -93.0, -93.0])
    init = tmp_path / "init.nc"
    _soil_start(init, lats, lons, np.array([1, 0, 1]), C.RRFS_DEPTHS_M)
    monkeypatch.setattr(C, "decode", lambda grib, work: (_rrfs_fields(12.0), HRRR))
    r = C.carry(init, tmp_path / "x.grib2", work=tmp_path, source="rrfs")
    with netCDF4.Dataset(init) as d:
        sm, ts = d["smois"][0], d["tslb"][0]
        assert np.allclose(sm[0], [0.10 + 0.01 * k for k in range(9)]) and np.allclose(ts[0], [270.0 + k for k in range(9)])
        assert np.allclose(sm[1:], 0.30) and np.allclose(ts[1:], 280.0)          # water and outside untouched
        assert list(np.round(d["skintemp"][0], 2)) == [290.0, 285.0, 285.0]
        assert list(np.round(d["snow"][0], 2)) == [12.0, 0.0, 0.0] and list(d["snowc"][0]) == [1.0, 0.0, 0.0]
        assert list(np.round(d["snowh"][0], 3)) == [0.02, 0.01, 0.01]
        assert list(np.round(d["vegfra"][0], 1)) == [12.0, 40.0, 40.0]
    assert r["source"] == "rrfs" and r["carried_cells"] == 1 and r["soil_depths_m"]["max_difference_m"] < 1e-6
    assert r["fields"]["smois[8]"]["rrfs_record"] == "SOILW:3-3 m below ground"


def test_rrfs_snow_flag_follows_the_init_rule(tmp_path, monkeypatch):
    init = tmp_path / "init.nc"
    _soil_start(init, np.array([41.0]), np.array([-93.0]), np.array([1]), C.RRFS_DEPTHS_M)
    monkeypatch.setattr(C, "decode", lambda grib, work: (_rrfs_fields(4.0), HRRR))   # thin snow: below 10 kg m-2
    C.carry(init, tmp_path / "x.grib2", work=tmp_path, source="rrfs")
    with netCDF4.Dataset(init) as d:
        assert float(d["snow"][0][0]) == 4.0 and float(d["snowc"][0][0]) == 0.0


def test_rrfs_refuses_other_soil_depths(tmp_path, monkeypatch):
    init = tmp_path / "init.nc"
    _soil_start(init, np.array([41.0]), np.array([-93.0]), np.array([1]), (0.05, 0.25, 0.7, 1.5))   # Noah's four
    monkeypatch.setattr(C, "decode", lambda grib, work: (_rrfs_fields(0.0), HRRR))
    with pytest.raises(C.CarryRefusal, match="soil depths"):
        C.carry(init, tmp_path / "x.grib2", work=tmp_path, source="rrfs")
    with netCDF4.Dataset(init) as d:
        assert np.allclose(d["smois"][0], 0.30)                                  # refused before any write


def test_rrfs_held_is_the_newest_posted_three_hourly_run():
    assert C.rrfs_held("2026111509") == ("2026111506", 3)
    assert C.rrfs_held("2026111512") == ("2026111509", 3)
    assert C.rrfs_held("2026111501") == ("2026111421", 4)


def test_rrfs_word_failure_stops_the_start(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise C.CarryRefusal("no network")
    monkeypatch.setattr(C, "fetch_records", boom)
    with pytest.raises(C.CarryRefusal):
        C.door_carry(tmp_path / "init.nc", row_id="hrrr", suite="hrrrv5", cycle="2026111509", lead=0, word="rrfs")


# land-start (21 Nov 2026): HRRR's snow depth carried alone met snow water the init had made on another stencil (the
# intermediate's bilinear water against the nearest HRRR depth); at a snow edge the pair read 1e10 kg m-3 and RUC's
# saturation lookup took its native fatal branch at step 1 (gdaq, 16 Jan 2024 12Z). Water and depth now come as one pair
# from one HRRR point, and the depth is held inside RUC's own density range (58.8 to 500 kg m-3).
def _hrrr_snow_fields(water, depth):
    ny, nx = 1059, 1799
    return {(2, 0, 0): np.ones((ny, nx)), (2, 0, 4): np.full((ny, nx), 12.0), (2, 0, 13): np.full((ny, nx), 0.1),
            (0, 1, 13): np.full((ny, nx), water), (0, 1, 11): np.full((ny, nx), depth)}


@pytest.mark.parametrize("water, depth, want_water, want_depth, want_flag", [
    (20.0, 0.25, 20.0, 0.25, 1.0),          # HRRR's own pair: 80 kg m-3, kept
    (20.0, 0.0, 20.0, 20.0 / 500.0, 1.0),   # water with no depth: the densest snow RUC keeps
    (20.0, 2.0, 20.0, 20.0 / 58.8, 1.0),    # 10 kg m-3: the lightest snow RUC keeps
    (0.0, 0.05, 0.0, 0.0, 0.0),             # depth with no water: no snow
    (4.0, 0.04, 4.0, 0.04, 0.0),            # thin snow: depth kept, flag by the init's rule (water >= 10 kg m-2)
])
def test_hrrr_snow_water_and_depth_are_one_pair_in_ruc_density_range(tmp_path, monkeypatch, water, depth,
                                                                      want_water, want_depth, want_flag):
    init = tmp_path / "init.nc"
    _soil_start(init, np.array([41.0]), np.array([-93.0]), np.array([1]), C.RRFS_DEPTHS_M)
    with netCDF4.Dataset(init, "r+") as d:
        d["snow"][0, :] = 30.0                                            # the init's water, from another stencil
        d["snowh"][0, :] = 0.15
    monkeypatch.setattr(C, "decode", lambda grib, work: (_hrrr_snow_fields(water, depth), HRRR))
    r = C.carry(init, tmp_path / "x.grib2", work=tmp_path, source="hrrr")
    with netCDF4.Dataset(init) as d:
        assert float(d["snow"][0][0]) == pytest.approx(want_water)
        assert float(d["snowh"][0][0]) == pytest.approx(want_depth, rel=1e-5)
        assert float(d["snowc"][0][0]) == want_flag
    assert r["fields"]["snow"]["hrrr_record"] == "WEASD"
    assert "snow_density_bounded" in r


def test_rrfs_row_snow_is_left_as_rrfs_published_it(tmp_path, monkeypatch):
    # A start with RRFS's land must not change: the density bound is the HRRR and GFS rows' (the RRFS pair is one
    # model state, cycled by RUC itself).
    init = tmp_path / "init.nc"
    _soil_start(init, np.array([41.0]), np.array([-93.0]), np.array([1]), C.RRFS_DEPTHS_M)
    f = _rrfs_fields(20.0)
    f[(0, 1, 11)] = np.full((1059, 1799), 0.5)                            # 40 kg m-3, below RUC's floor
    monkeypatch.setattr(C, "decode", lambda grib, work: (f, HRRR))
    r = C.carry(init, tmp_path / "x.grib2", work=tmp_path, source="rrfs")
    with netCDF4.Dataset(init) as d:
        assert float(d["snowh"][0][0]) == pytest.approx(0.5)
    assert "snow_density_bounded" not in r


def test_door_says_which_land_source_it_used(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(C, "fetch_records", lambda *a, **k: tmp_path / "x.grib2")
    monkeypatch.setattr(C, "carry", lambda init, grib, **k: {"fields": {}, "carried_cells": 5,
                                                               "land_cells_outside_hrrr": 2})
    out = C.door_carry(tmp_path / "init.nc", row_id="hrrr", suite="hrrrv5", cycle="2024011612", lead=0)
    assert out["land_source"].startswith("HRRR 2024011612 +0 h")
    assert "LAND SOURCE: HRRR 2024011612 +0 h" in capsys.readouterr().err

    def boom(*a, **k):
        raise C.CarryRefusal("no network")
    monkeypatch.setattr(C, "fetch_records", boom)
    out = C.door_carry(tmp_path / "init.nc", row_id="hrrr", suite="hrrrv5", cycle="2024011612", lead=0)
    assert out["land_source"].startswith("FALLBACK")
    assert "LAND SOURCE: FALLBACK" in capsys.readouterr().err

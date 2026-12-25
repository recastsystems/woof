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


def test_a_region_start_records_the_carry_and_the_files_new_digest(tmp_path, monkeypatch):
    import json
    init = tmp_path / "init.nc"
    init.write_bytes(b"as the producer wrote it")
    provenance = tmp_path / "init.nc.provenance.json"
    provenance.write_text(json.dumps({"physics_suite": "hrrrv5", "output": {"sha256": "old"}}))
    asked = []

    def carry(path, **words):
        asked.append(words)
        Path(path).write_bytes(b"with HRRR's cover")
        return {"word": "carry", "carried": True}
    monkeypatch.setattr(C, "door_carry", carry)
    monkeypatch.setenv("WOOF_HEX_HRRR_SURFACE", "table")
    C.start_carry(init, row_id="hrrr", suite="hrrrv5", cycle="2026-07-28T12", lead=3)
    assert asked == [{"row_id": "hrrr", "suite": "hrrrv5", "cycle": "2026072812", "lead": 3, "word": "table"}]
    asked.clear()
    monkeypatch.delenv("WOOF_HEX_HRRR_SURFACE", raising=False)   # HRRR's own land unless the table is asked for
    assert C.start_carry(init, row_id="hrrr", suite="hrrrv5", cycle="2026-07-28T12", lead=3)["carried"]
    assert asked == [{"row_id": "hrrr", "suite": "hrrrv5", "cycle": "2026072812", "lead": 3, "word": "carry"}]
    record = json.loads(provenance.read_text())
    import hashlib
    assert record["output"]["sha256"] == hashlib.sha256(init.read_bytes()).hexdigest()
    assert record["hrrr_surface"]["carried"] and record["physics_suite"] == "hrrrv5"
    for row, suite in (("gfs", "hrrrv5"), ("hrrr", "mesoscale_reference"), ("hrrr", None)):
        assert C.start_carry(init, row_id=row, suite=suite, cycle="2026-07-28T12", lead=0) is None
    assert len(asked) == 1
    monkeypatch.setenv("WOOF_HEX_HRRR_SURFACE", "live")
    with pytest.raises(C.CarryRefusal, match="'live' is not one of carry, table, rrfs"):
        C.start_carry(init, row_id="hrrr", suite="hrrrv5", cycle="2026-07-28T12", lead=0)


@pytest.mark.parametrize("word, source, suite, carried", [
    (None, "hrrr", "hrrrv5", True), ("carry", "hrrr", "hrrrv5", True), ("table", "hrrr", "hrrrv5", True),
    (None, "hrrr", "convection_permitting", False), ("carry", "gfs", "hrrrv5", False)])
def test_the_regional_door_carries_hrrrs_land_unless_the_table_is_asked_for(tmp_path, monkeypatch, word, source, suite, carried):
    import argparse
    from woof.hex import regional_door as door
    from test_regional_gfs_v17_start_receipt import _decoded_lead, _init_stage, _region
    args, value = _region(tmp_path, f"--forecast-arg=--physics-suite={suite}")
    _decoded_lead(tmp_path, value)
    if source == "hrrr":
        value["source"] = dict(value["source"], id="hrrr")
    asked = []
    monkeypatch.setattr(C, "door_carry", lambda init, **words: asked.append(words) or {"word": "carry", "carried": False})
    monkeypatch.delenv("WOOF_HEX_HRRR_SURFACE", raising=False)
    if word:
        monkeypatch.setenv("WOOF_HEX_HRRR_SURFACE", word)
    _init_stage(tmp_path, monkeypatch, args, value)
    assert [words["row_id"] for words in asked] == (["hrrr"] if carried else [])


@pytest.mark.parametrize("word, strict, depth", [(None, False, 0.5), ("source", False, 0.5), ("mpas", False, 0.25), (None, True, 0.5)])
def test_the_old_snow_depth_can_still_be_asked_for(tmp_path, monkeypatch, word, strict, depth):
    """The breakage: an hrrrv5 start took HRRR's depth from this step even with WOOF_HEX_SNOW_DEPTH=mpas. The blend rows,
    which call the door itself, keep HRRR's pair under strict numerics, as before the word existed."""
    from woof.hex import numerics
    monkeypatch.setattr(numerics, "is_strict", lambda: strict)
    monkeypatch.delenv("WOOF_HEX_SNOW_DEPTH", raising=False)
    if word:
        monkeypatch.setenv("WOOF_HEX_SNOW_DEPTH", word)
    init = tmp_path / "init.nc"
    _soil_start(init, np.array([41.0]), np.array([-93.0]), np.array([1]), C.RRFS_DEPTHS_M)
    monkeypatch.setattr(C, "decode", lambda grib, work: (_hrrr_snow_fields(50.0, 0.5), HRRR))
    assert C.door_carry(init, row_id="hrrr", suite="hrrrv5", cycle="2026020300", lead=0, grib=init)["carried"]
    with netCDF4.Dataset(init) as d:
        assert float(d["snow"][0][0]) == pytest.approx(50.0)
        assert float(d["snowh"][0][0]) == pytest.approx(depth)
        assert float(d["vegfra"][0][0]) == pytest.approx(12.0)  # the green cover comes either way


def _lat_lon_of(i, j, sphere_m):
    """The point at fractional cell (i, j) of HRRR's grid laid out on a sphere of ``sphere_m`` (the inverse projection)."""
    t1, lov = math.radians(38.5), math.radians(262.5)
    n = math.sin(t1)
    big_f = sphere_m * math.cos(t1) * math.tan(math.pi / 4 + t1 / 2) ** n / n
    la1, lo1 = math.radians(21.138123), math.radians(237.280472)
    rho1 = big_f / math.tan(math.pi / 4 + la1 / 2) ** n
    x = rho1 * math.sin(n * (lo1 - lov)) + 3000.0 * i
    y = -rho1 * math.cos(n * (lo1 - lov)) + 3000.0 * j
    lat = 2 * math.atan((big_f / math.hypot(x, y)) ** (1 / n)) - math.pi / 2
    return math.degrees(lat), math.degrees(lov + math.atan2(x, -y) / n) - 360.0


def test_hrrrs_cells_are_on_wrfs_sphere_and_its_domain_is_centred():
    centre = np.array([38.5]), np.array([-97.5])          # HRRR's own domain centre: the middle of 1799 x 1059 cells
    i, j = C.lambert_ij(*centre, HRRR, C.SPHERE_M["hrrr"])
    assert abs(i[0] - 899) < 1e-3 and abs(j[0] - 529) < 1e-3
    i, j = C.lambert_ij(*centre, HRRR, 6371229.0)         # the header's sphere puts it 0.6 km off
    assert np.hypot(i[0] - 899, j[0] - 529) * 3 > 0.5


@pytest.mark.parametrize("source,cell", [("hrrr", 1700), ("rrfs", 1701)])
def test_the_carry_reads_the_cell_the_point_lies_in(tmp_path, monkeypatch, source, cell):
    """0.35 of a cell east of cell 1700 on WRF's sphere. On the header's sphere, RRFS's own, that is nearest 1701, whose
    value an HRRR start took before."""
    lat, lon = _lat_lon_of(1700.35, 1000.0, 6370000.0)
    cover = np.broadcast_to(np.arange(1799, dtype="f8") - 1650.0, (1059, 1799))
    fields = {C.LAND: np.ones((1059, 1799)), (2, 0, 4): cover}
    monkeypatch.setattr(C, "decode", lambda grib, work: (fields, HRRR))
    monkeypatch.setitem(C.SPECS, "rrfs", tuple(s for s in C.SPECS["rrfs"] if s[4] is None))    # its surface records only
    init = tmp_path / "init.nc"
    _start(init, np.array([lat]), np.array([lon]), np.array([1]), np.array([0.0]))
    C.carry(init, tmp_path / "x.grib2", work=tmp_path, source=source)
    with netCDF4.Dataset(init) as d:
        assert float(d["vegfra"][0, 0]) == cell - 1650.0


def _analysis(monkeypatch, water=(180.0,), depth=(0.9,), readable=True):
    """A stand-in for woof's carried snow analysis; the list of the hours and snow it was asked with."""
    ingest = pytest.importorskip("woof.ingest.snow_analysis")
    from woof.hex import numerics, snow_analysis, snow_depth
    asked = []

    def carried(lat, lon, when, *, spacing_m, land, neighbours, water: np.ndarray, depth):
        asked.append((when.strftime("%Y%m%d%H"), np.array(water)))
        if readable is not True and len(asked) > readable:
            return None, None, {"analysis": "none: no network"}
        return np.where(land, WATER[:len(lat)], water), np.where(land, DEPTH[:len(lat)], depth), {
            "analysis": "snodas-conus", "analysis_time": "2026-02-03T06Z", "land_cells_covered": int(land.sum()),
            "water_mean_before_kg_m2": float(np.mean(water)), "water_mean_after_kg_m2": float(WATER[0])}

    WATER, DEPTH = np.resize(np.array(water, float), 64), np.resize(np.array(depth, float), 64)
    monkeypatch.setattr(ingest, "snow_on_a_mesh", carried, raising=False)
    monkeypatch.setattr(numerics, "is_strict", lambda: False)
    monkeypatch.delenv(snow_analysis.ENV, raising=False)
    monkeypatch.delenv(snow_depth.ENV, raising=False)
    return asked


def _mesh_start(path, lats, lons, land):
    """A RUC start with the mesh fields the snow analysis reads."""
    _soil_start(path, np.asarray(lats), np.asarray(lons), np.asarray(land), C.RRFS_DEPTHS_M)
    with netCDF4.Dataset(path, "r+") as d:
        d.createDimension("maxEdges", 6)
        d.createVariable("areaCell", "f8", ("nCells",))[:] = 7.8e6
        d.createVariable("cellsOnCell", "i4", ("nCells", "maxEdges"))[:] = 0
        d["snow"][0, :], d["snowh"][0, :] = 30.0, 0.15


@pytest.mark.parametrize("word", ["carry", "rrfs"])
def test_the_snow_analysis_is_still_in_the_start_after_the_carry(tmp_path, monkeypatch, word):
    """The breakage: a start from HRRR on hrrrv5 or an RRFS suite took the US snow analysis from its init and then HRRR's
    own thin snow from this step: 85 mm fell to 30 mm over Colorado on 22 Dec 2026, and the record still named the
    analysis."""
    from woof.hex.snow_analysis import observed_snow
    asked = _analysis(monkeypatch)
    init = tmp_path / "init.nc"
    _mesh_start(init, [41.0, 41.0], [-93.0, -92.0], [1, 0])
    assert observed_snow(init, "2026-02-03_03:00:00")["applied"]
    fields = _hrrr_snow_fields(20.0, 0.25) if word == "carry" else _rrfs_fields(20.0)
    monkeypatch.setattr(C, "decode", lambda grib, work: (fields, HRRR))
    monkeypatch.setattr(C, "fetch_records", lambda *a, **k: init)
    got = C.door_carry(init, row_id="hrrr", suite="hrrrv5", cycle="2026020300", lead=3, word=word)
    with netCDF4.Dataset(init) as d:
        assert float(d["snow"][0][0]) == pytest.approx(180.0) and float(d["snowh"][0][0]) == pytest.approx(0.9)
        assert float(d["snowc"][0][0]) == 1.0
        assert float(d["snow"][0][1]) == pytest.approx(30.0)                  # water keeps what it had
        assert float(d["vegfra"][0][0]) == pytest.approx(12.0)                # the rest of the carry stays
    assert got["carried"] and got["observed_snow"]["applied"]
    assert [hour for hour, _ in asked] == ["2026020303"] * 2                  # the hour of the start, not of the cycle
    assert asked[1][1][0] == pytest.approx(20.0)                              # laid over the snow the carry wrote


def test_the_record_says_so_when_the_analysis_could_not_be_laid_again(tmp_path, monkeypatch):
    """The breakage: the init's record kept observed_snow as applied over a start that held HRRR's own snow."""
    import json
    from woof.hex.snow_analysis import observed_snow
    _analysis(monkeypatch, readable=1)
    init = tmp_path / "init.nc"
    _mesh_start(init, [41.0], [-93.0], [1])
    provenance = tmp_path / "init.nc.provenance.json"
    provenance.write_text(json.dumps({"observed_snow": observed_snow(init, "2026-02-03_00:00:00"), "output": {}}))
    monkeypatch.setattr(C, "decode", lambda grib, work: (_hrrr_snow_fields(20.0, 0.25), HRRR))
    monkeypatch.setattr(C, "fetch_records", lambda *a, **k: init)
    monkeypatch.delenv("WOOF_HEX_HRRR_SURFACE", raising=False)
    C.start_carry(init, row_id="hrrr", suite="hrrrv5", cycle="2026-02-03T00", lead=0)
    record = json.loads(provenance.read_text())
    assert record["observed_snow"]["applied"] is False and "no network" in record["observed_snow"]["reason"]
    with netCDF4.Dataset(init) as d:
        assert float(d["snow"][0][0]) == pytest.approx(20.0)


def test_snow_the_carry_did_not_write_is_not_corrected_twice(tmp_path, monkeypatch):
    """Beyond the analysis's edge the source's snow is multiplied, so a second pass is kept to the cells the carry wrote."""
    from woof.hex.snow_analysis import observed_snow
    _analysis(monkeypatch, water=(180.0, 60.0), depth=(0.9, 0.3))
    init = tmp_path / "init.nc"
    _mesh_start(init, [41.0, 10.0], [-93.0, -93.0], [1, 1])                  # inside HRRR's grid, and outside it
    observed_snow(init, "2026-02-03_00:00:00")
    _analysis(monkeypatch, water=(180.0, 120.0), depth=(0.9, 0.6))           # what a second correction would give
    monkeypatch.setattr(C, "decode", lambda grib, work: (_hrrr_snow_fields(20.0, 0.25), HRRR))
    C.door_carry(init, row_id="hrrr", suite="hrrrv5", cycle="2026020300", lead=0, grib=init)
    with netCDF4.Dataset(init) as d:
        assert list(np.round(d["snow"][0], 3)) == [180.0, 60.0]


def test_a_country_start_that_refuses_the_carry_is_removed(tmp_path, monkeypatch):
    """The breakage: `country` ended in a traceback and left a start with half of its snow where the next step reads it."""
    from woof.hex import country_door
    from woof.hex.errors import MpasPortError
    init = tmp_path / "mesh.init.nc"
    init.write_bytes(b"half")

    def refuse(path, **start):
        raise C.CarryRefusal("the snow analysis could not be laid over the carried snow: disk full")

    monkeypatch.setattr(C, "start_carry", refuse)
    with pytest.raises(MpasPortError, match="disk full"):  # the kind the command line prints as one sentence
        country_door._carry_surface(init, row_id="hrrr", suite="hrrrv5", cycle="2026-12-22T21", lead=0)
    assert not init.exists()

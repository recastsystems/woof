"""The gfs_v17 start at glacier edges.

A land cell that is not glacier takes its land fields (soil moisture, soil temperature, snow, skin) from non-glacier
land points only, a glacier cell from glacier points only, and no land cell starts above its soil type's porosity.

THE BREAKAGE (60 and 15 km, GFS 8 Dec 2026 00Z): bilinear weights mixed glacier soil moisture (1.0, all frozen) into
the land cells beside the ice sheets, above their porosity; Noah-MP made soil moisture above 1 within about ten steps
and the run stopped on its soil range check.  ``test_no_land_cell_takes_glacier_values`` builds a whole start on the
card from a small synthetic analysis with a glacier beside sandy land, through the same door the forecast uses, and
fails on the start of gpuwm 3.0.13.
"""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest

from conftest import requires_gpu

SEA, LAND, ICE = 1, 2, 4


def _table():
    from woof import gfs_v17_start as gs
    return gs.read_noahmp_table(Path(gs.__file__).resolve().parent / "data" / "gfs_v17" / "noahmptable.tbl")


def test_split_moves_only_glacier_land_points():
    from woof import gfs_v17_start as gs
    stype = np.array([[LAND, LAND, SEA, ICE], [LAND, 0, LAND, SEA]], np.uint8)
    vtype = np.array([[15.0, 10.0, 15.0, 15.0], [np.nan, 15.0, 14.9999, 0.0]])
    out = gs.split_glacier_points(stype, vtype, 15)
    assert out.tolist() == [[gs.LANDICE, LAND, SEA, ICE], [LAND, 0, gs.LANDICE, SEA]]
    assert stype[0, 0] == LAND      # the input is not changed


def test_clamp_holds_non_glacier_cells_at_their_porosity():
    from woof import gfs_v17_start as gs
    table = _table()
    smcmax = np.asarray(table["smcmax"])
    # cells: sand (stype 1) wet above porosity, glacier (left at 1), urban on clay, water cell, dry loam
    vtype = np.array([10, table["isice"], table["isurban"], 17, 10])
    stype = np.array([1, 16, 12, 14, 6])
    is_land = np.array([True, True, True, False, True])
    smc = np.tile(np.array([0.9, 1.0, 0.6, 1.0, 0.2])[None, :], (4, 1))
    slc = np.tile(np.array([0.9, 0.0, 0.55, 1.0, 0.2])[None, :], (4, 1))
    smc2, slc2, changed = gs.clamp_soil_to_porosity(smc, slc, vtype, stype, is_land, table)
    assert changed == 2
    assert np.all(smc2[:, 0] == smcmax[0]) and np.all(slc2[:, 0] == smcmax[0])
    assert np.all(smc2[:, 1] == 1.0) and np.all(slc2[:, 1] == 0.0)          # glacier as the cold start makes it
    assert np.all(smc2[:, 2] == 0.45) and np.all(slc2[:, 2] == 0.45)        # urban porosity, as the cold start takes it
    assert np.all(smc2[:, 3] == 1.0)                                         # not land: untouched
    assert np.all(smc2[:, 4] == 0.2) and np.all(slc2[:, 4] == 0.2)
    assert smc[0, 0] == 0.9                                                  # the input is not changed


# ------------------------------------------------------------------------------------------------ a whole start
NONICE_SMC, ICE_SMC, NONICE_STC, ICE_STC = 0.25, 1.0, 271.0, 251.0


def _wps_record(endian, body: bytes) -> bytes:
    return struct.pack(endian + "i", len(body)) + body + struct.pack(endian + "i", len(body))


def _write_ozone(path: Path):
    e = ">"
    nx, ny = 36, 19
    out = b""
    for p in (100000.0, 50000.0, 1000.0):
        out += _wps_record(e, struct.pack(e + "i", 5))
        head = (b"2026-12-08_00:00:00".ljust(24) + struct.pack(e + "f", 0.0) + b"test".ljust(32) + b"O3MR".ljust(9)
                + b"kg kg-1".ljust(25) + b"ozone".ljust(46) + struct.pack(e + "f", p) + struct.pack(e + "3i", nx, ny, 0))
        out += _wps_record(e, head)
        out += _wps_record(e, b"SWCORNER" + struct.pack(e + "5f", -90.0, 0.0, 10.0, 10.0, 6371229.0))
        out += _wps_record(e, struct.pack(e + "i", 0))
        out += _wps_record(e, np.full((ny, nx), 1e-6 * (1 + p / 1e5), dtype=">f4").tobytes())
    path.write_bytes(out)


def _write_case(tmp: Path):
    from netCDF4 import Dataset
    from woof import gfs_v17_start as gs
    ny, nx = 60, 120
    slat = np.linspace(88.5, -88.5, ny)
    slon = np.arange(nx) * 3.0
    la, lo = np.meshgrid(slat, slon, indexing="ij")
    land = (la > 50) & (la < 86) & (lo > 279) & (lo < 359)
    glacier = land & (la > 62) & (la < 80) & (lo > 300) & (lo < 335)
    values = {name: np.full((ny, nx), 0.5) for name in {r[1] for r in gs.SURFACE_ROWS + gs.CATEGORICAL_ROWS}}
    values.update(
        land=land.astype(float), icec=np.zeros((ny, nx)), tmpsfc=np.where(glacier, 245.0, 272.0),
        tmp2m=np.full((ny, nx), 270.0), weasd=np.zeros((ny, nx)), snod=np.zeros((ny, nx)), veg=np.full((ny, nx), 50.0),
        tg3=np.where(glacier, 250.0, 275.0), cnwat=np.zeros((ny, nx)), sfcr=np.full((ny, nx), 0.01),
        vtype=np.where(glacier, 15.0, np.where(land, 10.0, 0.0)), sotyp=np.where(glacier, 16.0, np.where(land, 1.0, 0.0)),
        sltyp=np.where(land, 1.0, 0.0), orog=np.where(land, 500.0, 0.0))
    for k in range(1, 5):
        values[f"soilt{k}"] = np.where(glacier, ICE_STC, NONICE_STC)
        values[f"soilw{k}"] = np.where(glacier, ICE_SMC, np.where(land, NONICE_SMC, 1.0))
        values[f"soill{k}"] = np.where(glacier, 0.0, np.where(land, NONICE_SMC, 1.0))
    sfcanl = tmp / "sfcanl.nc"
    with Dataset(sfcanl, "w") as d:
        d.createDimension("time", 1)
        d.createDimension("grid_yt", ny)
        d.createDimension("grid_xt", nx)
        d.createVariable("grid_yt", "f8", ("grid_yt",))[:] = slat
        d.createVariable("grid_xt", "f8", ("grid_xt",))[:] = slon
        d.createVariable("lat", "f8", ("grid_yt", "grid_xt"))[:] = la
        d.createVariable("lon", "f8", ("grid_yt", "grid_xt"))[:] = lo
        for name, v in values.items():
            var = d.createVariable(name, "f4", ("time", "grid_yt", "grid_xt"))
            var[:] = v[None]
        d["snod"].units = "m"
        d["veg"].units = "%"
    rng = np.random.default_rng(7)
    n_land = 3000
    clat = np.concatenate([rng.uniform(52.0, 84.0, n_land), rng.uniform(-60.0, 40.0, 500)])
    clon = np.concatenate([rng.uniform(282.0, 356.0, n_land), rng.uniform(0.0, 360.0, 500)])
    landmask = np.concatenate([np.ones(n_land, np.int32), np.zeros(500, np.int32)])
    nlev = 3
    init = tmp / "init.nc"
    with Dataset(init, "w") as d:
        d.createDimension("Time", None)
        d.createDimension("nCells", clat.size)
        d.createDimension("nVertLevels", nlev)
        d.createVariable("latCell", "f8", ("nCells",))[:] = np.deg2rad(clat)
        d.createVariable("lonCell", "f8", ("nCells",))[:] = np.deg2rad(clon)
        d.createVariable("landmask", "i4", ("nCells",))[:] = landmask
        for name, col in (("rho", (1.1, 0.7, 0.3)), ("theta", (275.0, 290.0, 320.0)), ("qv", (0.004, 0.002, 1e-5))):
            var = d.createVariable(name, "f4", ("Time", "nCells", "nVertLevels"))
            var[0] = np.tile(np.array(col, np.float32)[None, :], (clat.size, 1))
    ozone = tmp / "o3.int"
    _write_ozone(ozone)
    return init, sfcanl, ozone


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("indexed", ["0", "1"])
def test_no_land_cell_takes_glacier_values(tmp_path, monkeypatch, indexed):
    from netCDF4 import Dataset
    from woof import gfs_v17_start as gs
    monkeypatch.setenv("WOOF_GFS_V17_START_INDEXED", indexed)
    table = _table()
    init, sfcanl, ozone = _write_case(tmp_path)
    out = tmp_path / "start.nc"
    gs.build_start(init, sfcanl, ozone, out, 12, table=table, log=lambda *a, **k: None)
    with Dataset(out) as d:
        d.set_auto_mask(False)
        vt = np.asarray(d["gfs_vtype"][:])
        st = np.asarray(d["gfs_stype"][:]).astype(int)
        land = np.asarray(d["gfs_slmsk"][:]) == 1
        smc = np.stack([np.asarray(d[f"gfs_smc{k}"][:]) for k in range(1, 5)])
        stc = np.stack([np.asarray(d[f"gfs_stc{k}"][:]) for k in range(1, 5)])
        tg3 = np.asarray(d["gfs_tg3"][:])
    ice = land & (vt == table["isice"])
    soil = land & ~ice
    assert ice.sum() > 100 and soil.sum() > 100
    porosity = np.asarray(table["smcmax"])[st[soil] - 1]
    assert np.all(smc[:, soil] <= porosity[None, :]), "a non-glacier land cell starts above its soil type's porosity"
    # the non-glacier cells beside the ice take the non-glacier values only (no mixing), and the ice cells the ice ones
    np.testing.assert_allclose(smc[:, soil], NONICE_SMC, rtol=0, atol=1e-12)
    np.testing.assert_allclose(stc[:, soil], NONICE_STC, rtol=0, atol=1e-9)
    np.testing.assert_allclose(tg3[soil], 275.0, rtol=0, atol=1e-9)
    # (the glacier soil temperature is the cold start's own, from the glacier's deep temperature, so its tg3 is read)
    np.testing.assert_allclose(tg3[ice], 250.0, rtol=0, atol=1e-9)
    assert np.all(smc[:, ice] == 1.0)


@requires_gpu
@pytest.mark.gpu
def test_the_blocking_height_is_measured_from_the_meshs_own_surface(tmp_path):
    """THE BREAKAGE THIS PREVENTS (2026-12-21): gfs_orog was the analysis's 13 km terrain at the cell centre, 386 m rms
    from the mean surface of a 120 km mountain cell, and the drag took the cell's highest terrain above that."""
    from netCDF4 import Dataset
    from woof import gfs_v17_start as gs
    init, sfcanl, ozone = _write_case(tmp_path)
    with Dataset(init, "a") as d:
        cells = len(d.dimensions["nCells"])
        surface = np.linspace(0.0, 4000.0, cells).astype(np.float32)
        d.createVariable("ter", "f4", ("nCells",))[:] = surface
    out = tmp_path / "start.nc"
    gs.build_start(init, sfcanl, ozone, out, 12, table=_table(), log=lambda *a, **k: None)
    with Dataset(out) as d:
        d.set_auto_mask(False)
        np.testing.assert_array_equal(np.asarray(d["gfs_orog"][:]), surface.astype(np.float64))

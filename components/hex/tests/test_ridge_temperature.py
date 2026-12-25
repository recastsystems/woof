"""Ground above the source's own takes the fall of the source's air, not 6.5 K per km: skin, upper soil and hour 0's 2 m value.

THE BREAKAGE (0.25 degree sources, 23 Dec 2026): on a clear winter night the ridges of the Appalachians stood out of the cold
air, and a start had them 4.7 K colder at 2 m than HRRR (AIFS, 22 Dec 2026 12Z, 250 to 400 m above AIFS's ground).
"""
from datetime import datetime

import numpy as np
import pytest

netCDF4 = pytest.importorskip("netCDF4")

from woof.hex import init_door, numerics, ridge_temperature as ridge, start_two_metre as two  # noqa: E402
from woof.hex.hrrr_intermediate import LatLonTarget, write_intermediate  # noqa: E402
from woof.hex.mpasphys.rrfs import cold_start_rrfs  # noqa: E402

BOX = LatLonTarget(south=30.0, west=-85.0, dlat=0.25, dlon=0.25, nx=24, ny=24)
DEPTHS = np.array([0.0, 0.01, 0.04, 0.1, 0.3, 0.6, 1.0, 1.6, 3.0])
GROUND = 300.0
#: height, land, snow (kg/m2), skin (K) of the start's cells: valley, level, ridge, snowy ridge near 0 C, sea with a height of 0
CELLS = [(100.0, 1, 0.0, 271.3), (300.0, 1, 0.0, 270.0), (700.0, 1, 0.0, 267.4), (700.0, 1, 30.0, 272.9), (0.0, 0, 0.0, 285.0)]


@pytest.fixture(autouse=True)
def default_numerics(monkeypatch):
    """The suite runs in strict numerics; a plain start does not."""
    monkeypatch.setattr(numerics, "is_strict", lambda: False)


def _met(path, *, t2=270.0, t850=277.0, t500=255.0, levels=True):
    """A clear night: the 2 m air 7 K colder than 850 hPa, 1,200 m above."""
    lat, _ = BOX.mesh()
    whole = lambda value: np.full(lat.shape, value, np.float32)  # noqa: E731
    row = lambda name, level, value: dict(field=name, units="", description="", level=level, values=whole(value))  # noqa: E731
    records = [row("TT", 200100.0, t2), row("SOILHGT", 200100.0, GROUND)]
    if levels:
        records += [row("TT", 85000.0, t850), row("GHT", 85000.0, 1500.0), row("TT", 50000.0, t500), row("GHT", 50000.0, 5700.0)]
    write_intermediate(path, records, valid_time=datetime(2026, 12, 22, 12), forecast_hour=0.0, map_source="ECMWF", target=BOX)
    return path


def _init(path, soil_type="ruc"):
    n, depths = len(CELLS), DEPTHS if soil_type == "ruc" else np.array([0.05, 0.25, 0.7, 1.5])
    height, land, snow, skin = (np.array(v) for v in zip(*CELLS))
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("Time", None), ds.createDimension("nCells", n), ds.createDimension("nSoilLevels", depths.size)
        ds.createDimension("nVertLevels", 2)
        ds.createVariable("latCell", "f8", ("nCells",))[:] = np.radians(np.full(n, 33.1))
        ds.createVariable("lonCell", "f8", ("nCells",))[:] = np.radians(280.0 - 0.3 * np.arange(n))
        ds.createVariable("ter", "f4", ("nCells",))[:] = height
        ds.createVariable("landmask", "i4", ("nCells",))[:] = land
        for name, values in (("skintemp", skin), ("snow", snow), ("xice", 0 * skin), ("t2m", np.full(n, 270.0))):
            ds.createVariable(name, "f4", ("Time", "nCells"))[0] = values
        ds.createVariable("zs", "f4", ("Time", "nCells", "nSoilLevels"))[0] = np.tile(depths, (n, 1))
        ds.createVariable("tslb", "f4", ("Time", "nCells", "nSoilLevels"))[0] = np.repeat(skin[:, None], depths.size, axis=1)
        ds.createVariable("theta", "f4", ("Time", "nCells", "nVertLevels"))[0] = np.full((n, 2), 280.0)
    return path


def _read(path):
    with netCDF4.Dataset(path) as ds:
        return np.asarray(ds["skintemp"][0]), np.asarray(ds["tslb"][0])


def test_a_ridge_over_a_cold_night_is_not_colder_than_the_valley(tmp_path):
    met = _met(tmp_path / "MET:2026-12-22_12")
    rate = float(ridge.fall(270.0, 277.0, 1500.0, 255.0, 5700.0, GROUND))
    assert -0.004 <= rate < 0.0                                       # the air gets warmer with height here
    init = _init(tmp_path / "init.nc")
    record = ridge.carry(init, met)
    skin, soil = _read(init)
    gained = (0.0065 - rate) * 400.0                                   # the ridge is 400 m above the source's ground
    assert record["applied"] and record["cells"] == 2 and 3.0 < gained <= 4.3
    assert skin[2] == pytest.approx(267.4 + gained, abs=0.01)
    assert soil[2] == pytest.approx(267.4 + gained * np.exp(-DEPTHS / ridge.REACH_M), abs=0.01)
    assert abs(soil[2, 6] - 267.4) < 0.01                              # a metre down nothing moves
    assert skin[3] == pytest.approx(273.15, abs=1e-3)                  # snow is not warmed above 0 C
    assert np.array_equal(skin[[0, 1, 4]], np.array([271.3, 270.0, 285.0], np.float32))   # valley, level ground, sea
    assert np.array_equal(soil[[0, 1, 4]], np.repeat(skin[[0, 1, 4]][:, None], 9, axis=1))


def test_hour_0_has_the_same_ridge(tmp_path):
    met, init = _met(tmp_path / "MET:2026-12-22_12"), _init(tmp_path / "init.nc")
    receipt = two.keep(init, met)
    moved = two.read(init)[0]["moved"]
    rate = float(ridge.fall(270.0, 277.0, 1500.0, 255.0, 5700.0, GROUND))
    assert receipt["kept"] and moved[2] == pytest.approx(-400.0 * rate, abs=1e-3) and moved[2] > 0.0
    assert moved[0] == pytest.approx(200.0 * 0.0065, abs=1e-4)         # below the source's ground 6.5 K per km stays


def test_high_ground_never_starts_colder_than_the_start_programs_have_it(tmp_path):
    """26 July 2026 00Z, Great Basin, GFS: with a fall of up to 8 K per km 69 stations went from -0.98 to -1.40 K."""
    met, init = _met(tmp_path / "MET:2026-07-26_00", t2=308.0, t850=290.0, t500=262.0), _init(tmp_path / "init.nc")
    assert ridge.fall(308.0, 290.0, 1500.0, 262.0, 5850.0, GROUND) == ridge.LAPSE == ridge.MOST
    was = init.read_bytes()
    assert ridge.carry(init, met)["cells"] == 0 and init.read_bytes() == was
    assert two.keep(init, met)["kept"] and two.read(init)[0]["moved"][2] == pytest.approx(-400.0 * 0.0065, abs=1e-4)


def test_ground_above_850_hpa_takes_half_of_each_fall():
    assert ridge.fall(276.0, 280.0, 1500.0, 256.0, 5700.0, 2200.0) == pytest.approx(
        0.5 * 24 / 4200 + 0.5 * (276.0 - 280.0 + 24 / 4200 * 1700) / 1000, abs=1e-6)


def test_without_pressure_levels_and_in_strict_numerics_the_start_keeps_its_bytes(tmp_path, monkeypatch):
    native, met = _met(tmp_path / "MET-hrrr", levels=False), _met(tmp_path / "MET-aifs")
    init = _init(tmp_path / "init.nc")
    was = init.read_bytes()
    record = ridge.carry(init, native)
    assert not record["applied"] and "6.5 K per km" in record["reason"] and init.read_bytes() == was
    monkeypatch.setenv(ridge.ENV, "fixed")
    assert not ridge.carry(init, met)["applied"] and init.read_bytes() == was
    monkeypatch.delenv(ridge.ENV)
    monkeypatch.setattr(numerics, "is_strict", lambda: True)
    assert not ridge.carry(init, met)["applied"] and init.read_bytes() == was
    monkeypatch.setattr(numerics, "is_strict", lambda: False)
    monkeypatch.setenv(ridge.ENV, "steep")
    with pytest.raises(ValueError, match="steep"):
        ridge.choice()


def test_noahs_four_layers_take_it_too(tmp_path):
    met, init = _met(tmp_path / "MET:2026-12-22_12"), _init(tmp_path / "init.nc", "noah")
    ridge.carry(init, met)
    skin, soil = _read(init)
    assert soil[2, 0] - 267.4 == pytest.approx((skin[2] - 267.4) * np.exp(-1 / 3), abs=0.01) and abs(soil[2, 3] - 267.4) < 0.01


def test_every_start_route_runs_the_step_between_the_snow_and_the_frozen_soil():
    import inspect
    for door in (cold_start_rrfs.run_rrfs_init, cold_start_rrfs.init_on_template, init_door.run_init_command):
        text = inspect.getsource(door)
        assert text.index("_snow_depth(") < text.index("_ridge_temperature(") < text.index("_frozen_soil("), door.__name__

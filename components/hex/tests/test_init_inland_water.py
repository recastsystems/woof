"""Unresolved inland water takes a lake temperature, not an ocean value searched from far away (woof hex 0.7.6,
convection_permitting zoom about 35.5N 97.5W, GFS 2026-12-08 06Z: Possum Kingdom 292.4 K, Lake Meredith 295.6 K
beside 273-278 K land, 827 of 1,093 hot 2 m cells in the core were these lakes)."""
from datetime import datetime
import inspect

import numpy as np
import pytest

netCDF4 = pytest.importorskip("netCDF4")

from woof.hex.hrrr_intermediate import LatLonTarget, write_intermediate  # noqa: E402
from woof.hex.init_door import inland_water_pass, run_init_command  # noqa: E402

TARGET = LatLonTarget(south=30.0, west=-105.0, dlat=0.25, dlon=0.25, nx=40, ny=24)
# cell: (lat, lon, landmask, xice, searched skin/sst)
CELLS = [
    (34.0, -101.0, 0, 0.0, 292.4),   # a reservoir GFS does not resolve: searched to the far ocean
    (30.3, -96.2, 0, 0.0, 292.4),    # coastal water beside the source's own water: keeps its value
    (33.0, -100.0, 1, 0.0, 276.0),   # land
    (34.5, -100.5, 0, 0.8, 271.2),   # ice-covered water
    (35.5, -104.5, 0, 0.0, 292.4),   # an unresolved lake where the second soil layer is frozen
]


def _met(path):
    lat, lon = TARGET.mesh()
    ocean = (lon >= -96.5) & (lat <= 30.75)
    landsea = np.where(ocean, 0.0, 1.0).astype(np.float32)
    soil1 = np.where(ocean, 0.0, 281.0).astype(np.float32)
    soil2 = np.where(ocean, 0.0, 289.0).astype(np.float32)
    skin = np.where(ocean, 292.4, 273.0).astype(np.float32)
    cold = (lat >= 35.0) & (lon <= -104.0)
    soil1[cold], soil2[cold], skin[cold] = 266.0, 268.0, 262.0
    records = [dict(field=name, units="", description="", level=200100.0, values=values)
               for name, values in (("LANDSEA", landsea), ("SKINTEMP", skin), ("ST000010", soil1),
                                    ("ST010040", soil2))]
    write_intermediate(path, records, valid_time=datetime(2026, 12, 8, 6), forecast_hour=0.0,
                       map_source="NCEP GFS", target=TARGET)
    return path


def _init(path):
    n = len(CELLS)
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("Time", None)
        ds.createDimension("nCells", n)
        ds.createDimension("nSoilLevels", 4)
        ds.createVariable("latCell", "f8", ("nCells",))[:] = np.radians([c[0] for c in CELLS])
        ds.createVariable("lonCell", "f8", ("nCells",))[:] = np.radians([c[1] % 360.0 for c in CELLS])
        ds.createVariable("landmask", "i4", ("nCells",))[:] = [c[2] for c in CELLS]
        ice = np.array([[c[3] for c in CELLS]], dtype=np.float32)
        ds.createVariable("xice", "f4", ("Time", "nCells"))[:] = ice
        ds.createVariable("seaice", "f4", ("Time", "nCells"))[:] = (ice > 0).astype(np.float32)
        skin = np.array([[c[4] for c in CELLS]], dtype=np.float32)
        for name in ("skintemp", "sst", "tmn"):
            ds.createVariable(name, "f4", ("Time", "nCells"))[:] = skin
        ds.createVariable("tslb", "f4", ("Time", "nCells", "nSoilLevels"))[:] = np.repeat(skin[..., None], 4, axis=2)
    return path


def _read(path):
    with netCDF4.Dataset(path) as ds:
        return {name: np.asarray(ds[name][:]) for name in ("skintemp", "sst", "tmn", "tslb")}


def test_unresolved_lake_takes_the_shallow_soil_temperature_not_the_far_ocean(tmp_path):
    met, init = _met(tmp_path / "MET:2026-12-08_06"), _init(tmp_path / "init.nc")
    record = inland_water_pass(init, met, {"applied": True})
    got = _read(init)
    assert record["applied"] and record["cells_changed"] == 2, record
    for name in ("skintemp", "sst", "tmn"):
        assert got[name][0, 0] == pytest.approx(285.0, abs=1e-3), (name, got[name])   # mean of 281, 289; was 292.4
        assert got[name][0, 4] == pytest.approx(262.0, abs=1e-3), (name, got[name])   # frozen: the source skin
        assert got[name][0, 1] == np.float32(292.4)                                    # resolved coastal water
        assert got[name][0, 2] == np.float32(276.0)                                    # land
        assert got[name][0, 3] == np.float32(271.2)                                    # ice
    assert np.allclose(got["tslb"][0, 0], 285.0, atol=1e-3) and np.allclose(got["tslb"][0, 4], 262.0, atol=1e-3)
    assert np.all(got["tslb"][0, 1:4] == np.repeat(np.array([292.4, 276.0, 271.2], np.float32)[:, None], 4, 1))


def test_strict_numerics_init_is_untouched(tmp_path):
    met, init = _met(tmp_path / "MET:2026-12-08_06"), _init(tmp_path / "init.nc")
    before = init.read_bytes()
    record = inland_water_pass(init, met, {"applied": False, "requested": "no"})
    assert not record["applied"] and init.read_bytes() == before


def test_the_init_door_runs_the_pass_after_the_engine():
    source = inspect.getsource(run_init_command)
    assert 'inland_water_pass(out, met, skin, start_time=arguments.start_time, sfc_met=input_paths.get("sfc_met"))' in source
    assert '"inland_water": inland_receipt' in source

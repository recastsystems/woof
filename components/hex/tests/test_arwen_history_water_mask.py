"""The ArWen-route history carries the water mask and a land-masked sea-surface temperature.

THE BREAKAGE (woof hex 0.7.6 walk, global-options-1, 8 Dec 2026): a gfs_v17 global run's cuda-history frames held
no ``xland`` or ``landmask``, so the products stage (products_door.regime_fields) never found open sea and never rendered
``var:wrf_sst``; a plain run wrote no ``sst`` at all, and a coupled-ocean run wrote ``sst`` with the land cells'
surface temperature, so a hand-drawn SST map filled the continents. The MPAS-route history carries ``xland`` and
MPAS-A's ``sst`` (0 K over land, which the map leaves blank) and rendered a masked SST map. The ArWen-route writer now
writes the init's ``xland`` and ``sst`` (0 K where the init's landmask is land) on every frame, and zeroes land in a
surface service's own ``sst``.
"""

from __future__ import annotations

import importlib.util
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from _layout import PACKAGE_DIR

RUNNER_PATH = PACKAGE_DIR / "drivers" / "run_cuda_v841_full_physics_x4.py"

netCDF4 = pytest.importorskip("netCDF4")

N = 6
LANDMASK = np.array([1, 0, 0, 1, 0, 0], dtype=np.int32)
XLAND = np.where(LANDMASK == 1, 1.0, 2.0).astype(np.float32)
INIT_SST = np.array([305.0, 290.0, 291.0, 250.0, 292.0, 293.0], dtype=np.float32)


@pytest.fixture()
def runner(monkeypatch):
    name = "_test_arwen_water_mask_runner"
    sys.modules.pop(name, None)
    spec = importlib.util.spec_from_file_location(name, RUNNER_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    for attribute, value in (("N_CELLS", N), ("N_EDGES", 12), ("N_LEVELS", 3),
                             ("N_INTERFACES", 4), ("N_SOIL_LEVELS", 0)):
        monkeypatch.setattr(module, attribute, value)
    yield module
    sys.modules.pop(name, None)


def _init(path, *, with_sst=True):
    with netCDF4.Dataset(path, "w") as dataset:
        dataset.createDimension("Time", 1)
        dataset.createDimension("nCells", N)
        dataset.createVariable("landmask", "i4", ("nCells",))[:] = LANDMASK
        dataset.createVariable("xland", "f4", ("Time", "nCells"))[:] = XLAND[None]
        if with_sst:
            dataset.createVariable("sst", "f4", ("Time", "nCells"))[:] = INIT_SST[None]
    return path


def _host(init_path, *, padded=False):
    cells = N + int(padded)
    mesh = SimpleNamespace(
        indexToCellID=np.arange(1, N + 1, dtype=np.int32), indexToEdgeID=np.arange(1, 13, dtype=np.int32),
        latEdge=np.zeros(12, np.float32), lonEdge=np.zeros(12, np.float32),
        latCell=np.radians(np.linspace(-50, 50, N)).astype(np.float32),
        lonCell=np.radians(np.linspace(0, 300, N)).astype(np.float32),
    )
    landmask = np.concatenate([LANDMASK, [0]])[:cells].astype(np.float32)
    xland = np.concatenate([XLAND, [2.0]])[:cells].astype(np.float32)
    host = {"prepared": SimpleNamespace(mesh=mesh),
            "constructor_values": {"terrain_height_m": np.zeros(cells, np.float32),
                                   "landmask": landmask, "xland": xland}}
    if init_path is not None:
        host["surface_init_path"] = str(init_path)
    return host


def _arrays(runner, **extra):
    n, z = runner.N_CELLS, runner.N_LEVELS
    arrays = {name: np.full((z, n), 1.0e-4, dtype=np.float32) for name in runner.SCALAR_NAMES}
    arrays.update(
        rho=np.ones((z, n), np.float32), theta=np.full((z, n), 300.0, np.float32),
        pressure=np.full((z, n), 9.0e4, np.float32), surface_pressure=np.full(n, 1.0e5, np.float32),
        rainc=np.zeros(n, np.float32), rainnc=np.zeros(n, np.float32), tsk=np.full(n, 290.0, np.float32),
    )
    arrays.update(extra)
    return arrays


def _write(runner, tmp_path, static, arrays, name="cuda-history.2026-12-07_13.00.00.nc"):
    path = tmp_path / name
    snapshot = {"arrays": arrays, "receipt": {"schema": runner.SNAPSHOT_SCHEMA, "label": "TEST", "step": 1}}
    runner.write_snapshot_netcdf(path, snapshot, static)
    return path


def test_static_fields_carry_the_water_mask_and_the_land_masked_init_sst(runner, tmp_path):
    static = runner._static_output_fields(_host(_init(tmp_path / "init.nc")))
    np.testing.assert_array_equal(static["xland"], XLAND)
    np.testing.assert_array_equal(static["sst"], np.where(LANDMASK == 1, 0.0, INIT_SST).astype(np.float32))


def test_a_limited_area_host_is_cut_to_the_domain(runner, tmp_path):
    static = runner._static_output_fields(_host(_init(tmp_path / "init.nc"), padded=True))
    assert static["xland"].shape == (N,) and static["sst"].shape == (N,)


def test_an_init_without_sst_still_writes_the_water_mask(runner, tmp_path):
    static = runner._static_output_fields(_host(_init(tmp_path / "init.nc", with_sst=False)))
    assert "sst" not in static
    np.testing.assert_array_equal(static["xland"], XLAND)


def test_a_host_without_a_surface_init_writes_the_frame_as_before(runner, tmp_path):
    static = runner._static_output_fields(_host(None))
    assert "xland" not in static and "sst" not in static
    path = _write(runner, tmp_path, static, _arrays(runner))
    with netCDF4.Dataset(path) as dataset:
        assert "xland" not in dataset.variables and "sst" not in dataset.variables


def test_a_plain_frame_carries_xland_and_sst_over_water_only(runner, tmp_path):
    static = runner._static_output_fields(_host(_init(tmp_path / "init.nc")))
    path = _write(runner, tmp_path, static, _arrays(runner))
    with netCDF4.Dataset(path) as dataset:
        assert dataset["xland"].dimensions == ("Time", "nCells")
        np.testing.assert_array_equal(dataset["xland"][0], XLAND)
        assert dataset["sst"].units == "K"
        np.testing.assert_array_equal(dataset["sst"][0], np.where(LANDMASK == 1, 0.0, INIT_SST))


def test_a_surface_service_sst_is_kept_over_water_and_zeroed_over_land(runner, tmp_path):
    static = runner._static_output_fields(_host(_init(tmp_path / "init.nc")))
    ocean_sst = np.array([310.0, 280.0, 281.0, 260.0, 282.0, 283.0], dtype=np.float32)
    path = _write(runner, tmp_path, static, _arrays(runner, sst=ocean_sst.copy()))
    with netCDF4.Dataset(path) as dataset:
        np.testing.assert_array_equal(dataset["sst"][0], np.where(LANDMASK == 1, 0.0, ocean_sst))


def test_the_products_stage_finds_open_sea_and_adds_the_sst_map(runner, tmp_path):
    from woof.hex import products_door

    init = _init(tmp_path / "init.nc")
    static = runner._static_output_fields(_host(init))
    frames = [_write(runner, tmp_path, static, _arrays(runner), name)
              for name in ("cuda-history.2026-12-07_12.00.00.nc", "cuda-history.2026-12-07_13.00.00.nc")]
    mesh = tmp_path / "mesh.nc"
    with netCDF4.Dataset(mesh, "w") as grid:
        grid.createDimension("nCells", N)
        grid.createVariable("latCell", "f8", ("nCells",))[:] = static["latCell"]
        grid.createVariable("lonCell", "f8", ("nCells",))[:] = static["lonCell"]
    fields = products_door.regime_fields(mesh, frames)
    assert fields is not None and "water" in fields
    added, why = products_door.regime_products(fields, "global", mesh)
    assert "var:wrf_sst" in added and "open sea" in why


VEGETATION = {"ivgtyp": np.array([12, 17, 17, 1, 17, 17], np.int32), "shdmin": np.linspace(1, 6, N, dtype=np.float32),
              "shdmax": np.linspace(60, 90, N, dtype=np.float32)}


def _vegetated_init(tmp_path):
    init = _init(tmp_path / "init.nc")
    with netCDF4.Dataset(init, "a") as dataset:
        for name, value in VEGETATION.items():
            dataset.createVariable(name, value.dtype.str[1:], ("nCells",))[:] = value
    return init


def test_every_frame_carries_the_vegetation_a_grib2_file_reads(runner, tmp_path):
    """No frame of this route had the vegetation type or the bounds of its fraction, so a GRIB2 file left them out."""
    host = _host(_vegetated_init(tmp_path))
    # what the physics runs with, not what the init holds: a lake folded to open water keeps the model's category
    host["constructor_values"].update(ivgtyp=np.array([12, 17, 17, 2, 17, 17], np.int32),
                                      vegfra=np.linspace(10, 60, N, dtype=np.float32))
    static = runner._static_output_fields(host)
    path = _write(runner, tmp_path, static, _arrays(runner))
    with netCDF4.Dataset(path) as dataset:
        np.testing.assert_array_equal(dataset["ivgtyp"][0], [12, 17, 17, 2, 17, 17])
        np.testing.assert_allclose(dataset["vegfra"][0], np.linspace(10, 60, N))
        np.testing.assert_allclose(dataset["shdmin"][0], VEGETATION["shdmin"])
        np.testing.assert_allclose(dataset["shdmax"][0], VEGETATION["shdmax"])
        assert {dataset[name].units for name in ("vegfra", "shdmin", "shdmax")} == {"percent"}


def test_a_gfs_v17_frame_carries_the_suites_own_vegetation(runner, tmp_path):
    init = _vegetated_init(tmp_path)
    with netCDF4.Dataset(str(init) + ".gfs_v17.nc", "w") as start:
        start.createDimension("nCells", N)
        for name, value in (("gfs_vtype", 7.0), ("gfs_vfrac", 0.4), ("gfs_shdmin", 0.1), ("gfs_shdmax", 0.8)):
            start.createVariable(name, "f8", ("nCells",))[:] = value
    static = runner._static_output_fields(_host(init))
    for name, value in (("ivgtyp", 7.0), ("vegfra", 40.0), ("shdmin", 10.0), ("shdmax", 80.0)):
        np.testing.assert_allclose(static[name], value, rtol=1e-6)


def test_the_frame_has_mpas_two_metre_potential_temperature_and_units_for_the_surface_layer(runner, tmp_path):
    static = runner._static_output_fields(_host(_init(tmp_path / "init.nc")))
    surface = np.linspace(7.0e4, 1.02e5, N, dtype=np.float32)
    t2 = np.linspace(260.0, 300.0, N, dtype=np.float32)
    path = _write(runner, tmp_path, static, _arrays(runner, t2=t2, surface_pressure=surface,
                                                    ust=np.full(N, 0.3, np.float32), znt=np.full(N, 0.1, np.float32)))
    with netCDF4.Dataset(path) as dataset:
        np.testing.assert_allclose(dataset["th2m"][0], t2 * (1.0e5 / surface) ** (287.0 / 1004.5), rtol=1e-6)
        assert (dataset["th2m"].units, dataset["ust"].units, dataset["znt"].units) == ("K", "m s^{-1}", "m")
        assert dataset["ust"].long_name == "U* in similarity theory"

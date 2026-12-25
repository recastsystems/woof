"""An exported frame names woof hex, its version, suite and mesh, the MPAS-A release its history names, and declares
SST's missing value.

THE BREAKAGE THIS PREVENTS (0.7.13 ``woof hex export`` of an MPAS-A v8.4.2 history): every frame said
``TITLE = "MPAS-A v8.4.1 CUDA port history resampled for rw_wrfbatch"`` and ``MPAS_SOURCE = "MPAS-A v8.4.1 full-physics
CUDA port"`` and carried an internal ``MPAS_NONCLAIM`` note, never the product's name or version, and SST was NaN over
land, a third of the globe, with no fill value.  CPU.
"""
from __future__ import annotations

import numpy as np

from woof.hex import __version__, export_door

CONVERTER_TITLE = "MPAS-A v8.4.1 CUDA port history resampled for rw_wrfbatch"


def _frame(path, fmt="NETCDF3_64BIT_OFFSET"):
    import netCDF4
    sst = np.full((1, 4, 6), 290.0, np.float32)
    sst[0, :, :2] = np.nan                          # land
    with netCDF4.Dataset(path, "w", format=fmt) as ds:
        ds.createDimension("Time", None)
        ds.createDimension("south_north", 4)
        ds.createDimension("west_east", 6)
        ds.setncattr("TITLE", CONVERTER_TITLE)
        ds.setncattr("MPAS_SOURCE", "MPAS-A v8.4.1 full-physics CUDA port")
        ds.setncattr("MPAS_NONCLAIM", "product remap for display: accumulations are area-conservative to the "
                                      "reported quadrature error; not a forecast-skill claim")
        ds.setncattr("MPAS_NATIVE_NCELLS", np.int32(163842))
        ds.createVariable("SST", "f4", ("Time", "south_north", "west_east"))[:] = sst
        ds.createVariable("T2", "f4", ("Time", "south_north", "west_east"))[:] = np.full((1, 4, 6), 280.0, np.float32)
    return sst


def _history(path, **attrs):
    import netCDF4
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("nCells", 3)
        for name, value in attrs.items():
            ds.setncattr(name, value)
    return path


def test_a_default_run_frame_names_the_product(tmp_path):
    import netCDF4
    frame = tmp_path / "wrfout_d01_2024-05-21_18_00_00"
    sst = _frame(frame)
    history = _history(tmp_path / "history.2024-05-21_18.00.00.nc", gpuwm_hex_version="0.7.15", gpuwm_version="3.0.20",
                       config_physics_suite="hrrrv5", git_version="gpuwm-hex-0.7.15", source="woof hex 0.7.15")
    assert export_door.name_the_product(frame, history)
    with netCDF4.Dataset(frame) as ds:
        attrs = {name: ds.getncattr(name) for name in ds.ncattrs()}
        ds.set_auto_mask(False)
        got = np.asarray(ds["SST"][:])
        missing = ds["SST"].getncattr("missing_value")
        t2 = np.asarray(ds["T2"][:])
    assert attrs["TITLE"] == "woof hex 0.7.15 forecast, hrrrv5 physics, 163,842-cell mesh, on a latitude-longitude grid"
    assert attrs["MPAS_SOURCE"] == "woof hex 0.7.15 with woof 3.0.20"
    assert "MPAS_NONCLAIM" not in attrs and "8.4.1" not in " ".join(map(str, attrs.values()))
    assert np.isnan(missing)
    assert np.array_equal(np.isnan(got), np.isnan(sst)) and np.array_equal(got[~np.isnan(got)], sst[~np.isnan(sst)])
    assert (t2 == 280.0).all()
    with netCDF4.Dataset(frame) as ds:   # a CF reader masks the land
        assert int(np.ma.count_masked(ds["SST"][:])) == 8


def test_an_exact_mode_frame_names_the_mpas_release_its_history_names(tmp_path):
    import netCDF4
    frame = tmp_path / "wrfout_d01_2024-05-21_18_00_00"
    _frame(frame, fmt="NETCDF4")
    history = _history(tmp_path / "history.nc", source="MPAS", git_version="v8.4.2-dirty",
                       config_physics_suite="mesoscale_reference")
    assert export_door.name_the_product(frame, history)
    with netCDF4.Dataset(frame) as ds:
        title, source = ds.getncattr("TITLE"), ds.getncattr("MPAS_SOURCE")
    assert title.startswith(f"woof hex {__version__} forecast")   # the history names no woof hex release
    assert ", mesoscale_reference physics, 163,842-cell mesh" in title
    assert source.endswith(", MPAS-A v8.4.2")


def test_a_stand_in_frame_is_filed_as_written(tmp_path):
    path = tmp_path / "wrfout_d01_2018-01-15_06_00_00"
    path.write_bytes(b"stand-in frame")
    assert not export_door.name_the_product(path, None)
    assert path.read_bytes() == b"stand-in frame"

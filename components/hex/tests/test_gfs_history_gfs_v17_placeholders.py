"""On the gfs_v17 route the GFS history stream reads no WOOF-ArWen placeholder field (0.7.6 user walk).

THE BREAKAGE THIS PREVENTS (60 km global gfs_v17 from GFS): the GFS v17 physics group never writes the WOOF-ArWen surface
driver's boundary radiation fluxes, ground flux, canopy water or shdmax/shdmin, so those engine-driver fields keep
their launch fill (zeros; shdmax 90, shdmin 10).  The stream took the first source name present, so gfs-sfcf files
carried 21 all-zero flux fields at every hour (ulwrf_avetoa 0 while the history olr read 78-409 W/m2) and constant
shdmax/shdmin.  Every other suite writes those fields itself and keeps reading them.
"""
from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex import gfs_history as gh

N = 5


def _backend(*, gfs_group: bool, rad: bool = False):
    # the ArWen surface driver's launch fill, which the GFS v17 group never overwrites
    placeholders = ("qfx", "canwat", "grdflx", "shdmax", "shdmin",
                    *(side + suffix for side in ("sw", "lw")
                      for suffix in ("upt", "uptc", "dnt", "dntc", "upb", "upbc", "dnb", "dnbc")))
    fields = {name: np.zeros((1, N), dtype=np.float32) for name in placeholders}
    fields["shdmax"][...] = 90.0
    fields["shdmin"][...] = 10.0
    rng = np.random.default_rng(3)
    fields.update(t2=np.full((1, N), 290.0, np.float32), q2=np.full((1, N), 0.01, np.float32),
                  u10=np.ones((1, N), np.float32), v10=np.ones((1, N), np.float32),
                  hfx=np.full((1, N), 20.0, np.float32), lh=np.full((1, N), 90.0, np.float32),
                  tsk=np.full((1, N), 291.0, np.float32),
                  swdown=rng.uniform(0.0, 900.0, (1, N)).astype(np.float32),
                  glw=rng.uniform(250.0, 400.0, (1, N)).astype(np.float32))
    drv = SimpleNamespace(fields=fields, olr=rng.uniform(80.0, 380.0, N).astype(np.float32))
    if rad:
        drv.radiation_callable = SimpleNamespace(diagnostics=("LWUPT", "SWDNB"))
        drv.radiation_flux_diagnostics = np.zeros((2, N), dtype=np.float32)
    seam = SimpleNamespace(gfs_physics_group=gfs_group, _driver=drv, accumulated_precipitation=lambda: {},
                           gfs_diagnostics={})
    return SimpleNamespace(_seam=seam), drv


def _frame(backend):
    stream = gh.GfsHistory(np, n_cells=N)
    stream.seed(gh.step_fields(backend, np), t_seconds=0.0)
    for k in range(1, 4):
        stream.update(gh.step_fields(backend, np), t_seconds=1200.0 * k, dt_seconds=1200.0)
    rows, _ = stream.take(3600.0)
    return stream, rows


def test_gfs_v17_rows_read_the_published_fluxes_not_the_placeholders():
    backend, drv = _backend(gfs_group=True, rad=True)
    stream, rows = _frame(backend)
    # outgoing longwave falls through to the suite's olr; the surface means to swdown and glw
    assert stream.found["ulwrf_avetoa"] == "olr"
    np.testing.assert_allclose(rows["ulwrf_avetoa"], drv.olr, rtol=1e-6)
    assert stream.found["dswrf_ave"] == "swdown" and stream.found["dlwrf_ave"] == "glw"
    np.testing.assert_allclose(rows["dswrf_ave"], drv.fields["swdown"].reshape(-1), rtol=1e-6)
    # no row of the file is an all-zero flux or a constant 90 / 10 vegetation bound after f000
    for name, value in rows.items():
        if name.endswith(("wrf", "wrf_ave", "wrf_avetoa", "_ave")) or name in ("gflux", "gflux_ave", "cnwat",
                                                                                 "albdo_ave") or name.startswith("cs"):
            assert np.any(value != 0.0), name
    assert "shdmax" not in rows and "shdmin" not in rows
    for name in ("gflux", "gflux_ave", "cnwat", "albdo_ave", "csulftoa", "uswrf_avetoa", "ulwrf"):
        assert name not in rows, name


def test_gfs_v17_scheme_publication_still_fills_its_row():
    backend, _drv = _backend(gfs_group=True)
    backend._seam.gfs_diagnostics = {"shdmax": np.full(N, 61.0, np.float32),
                                     "grdflx": np.full(N, -12.0, np.float32)}
    _stream, rows = _frame(backend)
    np.testing.assert_allclose(rows["shdmax"], 61.0)
    np.testing.assert_allclose(rows["gflux"], -12.0)


@pytest.mark.parametrize("group", [True, False], ids=["gfs_v17", "other suites"])
def test_the_runoff_rows_hold_the_hours_runoff(monkeypatch, group):
    """Both were left out of every gfs-sfcf file: storm runoff, and all runoff with what drains out of the soil."""
    engine = SimpleNamespace(_GFS_LAND_PUBLISH=(("sfcrunoff", "x", 1.0), ("udrunoff", "y", 1.0)))
    monkeypatch.setitem(sys.modules, "woof.core.mpas_column_suite", engine)
    backend, drv = _backend(gfs_group=group)
    drv.fields.update(sfcrunoff=np.full((1, N), 2.0, np.float32), udrunoff=np.full((1, N), 7.0, np.float32))
    stream = gh.GfsHistory(np, n_cells=N)
    stream.seed(gh.step_fields(backend, np), t_seconds=0.0)
    for hour, (storm, all_of_it) in enumerate(((0.5, 2.0), (0.0, 1.0)), start=1):
        drv.fields["sfcrunoff"] += np.float32(storm)
        drv.fields["udrunoff"] += np.float32(all_of_it - storm)
        stream.update(gh.step_fields(backend, np), t_seconds=3600.0 * hour, dt_seconds=3600.0)
        rows, _ = stream.take(3600.0 * hour)
        np.testing.assert_allclose(rows["ssrun_acc"], storm)
        np.testing.assert_allclose(rows["watr_acc"], all_of_it)
    del engine._GFS_LAND_PUBLISH                   # an engine that publishes neither: no row of its launch fill
    assert ("runoff_total" in gh.step_fields(backend, np)) == (not group)


def test_the_land_classes_are_the_ones_the_suite_runs_on():
    """The breakage: sotyp and vtype were WPS's classes while the land ran on the GFS start's."""
    for group, soil, plant in ((True, 6, 9), (False, 3, 10)):
        backend, drv = _backend(gfs_group=group)
        drv.fields.update(isltyp=np.full((1, N), 3, np.int32), ivgtyp=np.full((1, N), 10, np.int32))
        backend._seam._gfs_host = SimpleNamespace(f={"soil_type_classification": np.full(N, 6, np.int32),
                                                     "vegetation_type_classification": np.full(N, 9, np.int32)})
        _stream, rows = _frame(backend)
        np.testing.assert_array_equal(rows["sotyp"], soil)
        np.testing.assert_array_equal(rows["vtype"], plant)


def _start_file(path):
    import netCDF4
    with netCDF4.Dataset(path, "w") as d:
        d.createDimension("cell", N)
        for name, values in (("gfs_vtype", [9, 9, 1, 17, 15]), ("gfs_stype", [6, 5, 4, 0, 16]),
                             ("gfs_slmsk", [1, 1, 1, 0, 2])):
            d.createVariable(name, "f8", ("cell",))[:] = values
    return str(path)


def test_hour_zero_takes_the_land_classes_and_the_mask_from_the_suites_start_file(tmp_path):
    """The breakage: the suite's fields exist from its first step on, so hour 0 still named WPS's classes and mask,
    and a cell the suite runs as water stayed land in the file at every hour."""
    order = np.array([4, 3, 2, 1, 0])
    for cells in (None, order):
        backend, drv = _backend(gfs_group=True)
        drv.fields.update(isltyp=np.full((1, N), 3, np.int32), ivgtyp=np.full((1, N), 10, np.int32),
                          xland=np.ones((1, N), np.float32), xice=np.zeros((1, N), np.float32))
        backend._seam._gfs_host = None
        backend._seam._gfs_args = {"start_file": _start_file(tmp_path / "start.nc"), "cells": cells}
        stream = gh.GfsHistory(np, n_cells=N)
        stream.seed(gh.step_fields(backend, np), t_seconds=0.0)
        rows, _ = stream.take(0.0)
        pick = np.arange(N) if cells is None else order
        np.testing.assert_array_equal(rows["vtype"], np.array([9, 9, 1, 17, 15])[pick])
        np.testing.assert_array_equal(rows["sotyp"], np.array([6, 5, 4, 0, 16])[pick])
        np.testing.assert_array_equal(rows["land"], np.array([1, 1, 1, 0, 2])[pick])
        # after the first step the live fields count: the ice of cell 4 has melted
        backend._seam._gfs_host = SimpleNamespace(f={"soil_type_classification": np.full(N, 6, np.int32),
                                                     "vegetation_type_classification": np.full(N, 9, np.int32),
                                                     "area_type": np.array([1, 1, 1, 0, 0], np.float32)[pick]})
        stream.update(gh.step_fields(backend, np), t_seconds=1200.0, dt_seconds=1200.0)
        rows, _ = stream.take(1200.0)
        np.testing.assert_array_equal(rows["land"], np.array([1, 1, 1, 0, 0])[pick])
        assert stream.found["land"] == "the suite's sea-land-ice mask"


def test_every_other_suite_reads_its_own_driver_fields():
    backend, _drv = _backend(gfs_group=False)
    stream, rows = _frame(backend)
    assert stream.found["ulwrf_avetoa"] == "lwupt"
    np.testing.assert_allclose(rows["shdmax"], 90.0)
    assert "gflux" in rows

"""On the gfs_v17 route the GFS history stream reads no WOOF-ArWen placeholder field (0.7.6 user walk).

THE BREAKAGE THIS PREVENTS (60 km global gfs_v17 from GFS): the GFS v17 physics group never writes the WOOF-ArWen surface
driver's boundary radiation fluxes, ground flux, canopy water or shdmax/shdmin, so those engine-driver fields keep
their launch fill (zeros; shdmax 90, shdmin 10).  The stream took the first source name present, so gfs-sfcf files
carried 21 all-zero flux fields at every hour (ulwrf_avetoa 0 while the history olr read 78-409 W/m2) and constant
shdmax/shdmin.  Every other suite writes those fields itself and keeps reading them.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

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


def test_every_other_suite_reads_its_own_driver_fields():
    backend, _drv = _backend(gfs_group=False)
    stream, rows = _frame(backend)
    assert stream.found["ulwrf_avetoa"] == "lwupt"
    np.testing.assert_allclose(rows["shdmax"], 90.0)
    assert "gflux" in rows

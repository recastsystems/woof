"""The coupled ocean's ice for the gfs-sfcf rows is published on hex's seam and never on woof's PhysicsDriver.

THE BREAKAGE THIS PREVENTS (published woof hex 0.7.8 with gpuwm 3.0.15 and 3.0.16, 120 km gfs_v17 globe, 1 degree
ocean, ``--ocean-mode=coupled --coupled-ocean-sea-ice=mevp``, 16 Dec 2026): ``_publish_gfs_v17`` set
``drv.gfs_diagnostics`` on woof's driver; the history capture at the first step builds woof's restart manifest,
which refuses every unclassified driver attribute, and the run stopped with "PhysicsDriver attribute
'gfs_diagnostics' is not classified in the restart manifest".
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex import gfs_history as gh


def _coupled(cp, drv):
    from woof.hex.ocean_coupled import CoupledOcean

    class FakeHost:
        def invalidate_masks(self, reason):
            pass

    obj = object.__new__(CoupledOcean)
    obj.owned = cp.asarray([True, True, True])
    obj.ocean_frac = cp.asarray([1.0, 1.0, 1.0], dtype=cp.float64)
    seam = SimpleNamespace(_gfs_host=FakeHost(), _driver=drv)
    obj.service = SimpleNamespace(owned={}, backend=SimpleNamespace(_seam=seam))
    obj._ice_atm = {
        "ice_conc": cp.asarray([0.05, 0.60, 0.80], dtype=cp.float64),
        "ice_thickness_m": cp.asarray([0.10, 1.20, 1.80], dtype=cp.float64),
        "ice_tsfc_k": cp.asarray([271.0, 265.0, 262.0], dtype=cp.float64),
        "snow_weasd_kg_m2": cp.asarray([0.0, 10.0, 25.0], dtype=cp.float64),
    }
    f32 = lambda v: cp.asarray(v, dtype=cp.float32)
    gf = {
        "reference_sea_surface_temperature": f32([273.0, 272.0, 271.4]),
        "sea_surface_temperature": f32([273.0, 272.0, 271.4]),
        "min_sea_ice_area_fraction": 0.15,
        "land_area_fraction": f32([0.0, 0.0, 0.0]),
        "area_type": f32([2.0, 0.0, 2.0]),
        "sea_land_ice_mask": cp.asarray([2, 0, 2], dtype=cp.int32),
        "sea_ice_area_fraction_of_sea_area_fraction": f32([0.5, 0.0, 0.75]),
        "sea_ice_thickness": f32([1.0, 0.0, 1.5]),
        "surface_skin_temperature_over_ice": f32([268.0, 271.35, 263.0]),
        "water_equivalent_accumulated_snow_depth_over_ice": f32([5.0, 0.0, 20.0]),
        "temperature_in_ice_layer": f32([[268.0, 0.0, 260.0], [269.0, 0.0, 261.0]]),
    }
    obj._publish_gfs_v17(gf, cp.asarray([273.5, 271.4, 271.4], dtype=cp.float64))
    return seam, gf


def test_mevp_publication_adds_nothing_to_gpuwms_driver():
    cp = pytest.importorskip("cupy")
    drv = SimpleNamespace(fields={})
    before = dict(vars(drv))
    seam, gf = _coupled(cp, drv)
    assert vars(drv) == before, f"hex added {sorted(set(vars(drv)) - set(before))} to woof's PhysicsDriver"
    published = seam.gfs_diagnostics
    assert published["coupled_sea_ice_fraction"] is gf["sea_ice_area_fraction_of_sea_area_fraction"]
    assert published["coupled_sea_ice_thickness"] is gf["sea_ice_thickness"]


def test_mevp_publication_passes_gpuwms_driver_attribute_coverage():
    """woof's own check, on the attributes the publication leaves on the driver."""
    cp = pytest.importorskip("cupy")
    restart = pytest.importorskip("woof.io.restart")
    drv = SimpleNamespace(fields={})
    _coupled(cp, drv)
    classified = (restart.DRIVER_SERIALIZED_ATTRS | restart.DRIVER_REBUILT_ATTRS
                  | restart.DRIVER_CHECKPOINT_ONLY_ATTRS)
    assert set(vars(drv)) <= classified, sorted(set(vars(drv)) - classified)


def test_the_icec_row_reads_the_coupled_ice_from_the_seam():
    n = 3
    fields = {name: np.full((1, n), value, np.float32)
              for name, value in (("t2", 290.0), ("q2", 0.01), ("u10", 1.0), ("v10", 1.0), ("hfx", 20.0),
                                  ("lh", 90.0), ("tsk", 291.0), ("swdown", 300.0), ("glw", 330.0),
                                  ("xice", 0.9))}
    drv = SimpleNamespace(fields=fields, olr=np.full(n, 240.0, np.float32))
    ice = np.asarray([0.0, 0.6, 0.75], np.float32)
    seam = SimpleNamespace(gfs_physics_group=True, _driver=drv, accumulated_precipitation=lambda: {},
                           gfs_diagnostics={"coupled_sea_ice_fraction": ice})
    stream = gh.GfsHistory(np, n_cells=n)
    backend = SimpleNamespace(_seam=seam)
    stream.seed(gh.step_fields(backend, np), t_seconds=0.0)
    stream.update(gh.step_fields(backend, np), t_seconds=1200.0, dt_seconds=1200.0)
    rows, _ = stream.take(1200.0)
    np.testing.assert_allclose(rows["icec"], ice)


def test_history_xice_and_gfs_sfcf_icec_agree_at_a_coupling_step():
    """THE BREAKAGE THIS PREVENTS (published 0.7.8 with the manifest fix, 120 km gfs_v17 globe, 1 degree ocean, mEVP,
    1 h): the history frame's xice held the ice the step ran on (woof publishes it during physics) and gfs-sfcf icec
    the ice after the coupling, so at 01Z the two files of one frame differed in 1,902 cells (by up to 0.003), with
    1,932 cells of ice."""
    cp = pytest.importorskip("cupy")
    n = 3
    start = {"xice": 0.9, "t2": 290.0, "q2": 0.01, "u10": 1.0, "v10": 1.0, "hfx": 20.0, "lh": 90.0, "tsk": 291.0,
             "swdown": 300.0, "glw": 330.0}
    fields = {name: cp.full((1, n), value, cp.float32) for name, value in start.items()}
    drv = SimpleNamespace(fields=fields, olr=cp.full(n, 240.0, cp.float32))
    before = set(vars(drv))
    seam, gf = _coupled(cp, drv)
    assert set(vars(drv)) == before
    seam.gfs_physics_group = True
    seam.accumulated_precipitation = lambda: {}
    stream = gh.GfsHistory(cp, n_cells=n)
    backend = SimpleNamespace(_seam=seam)
    stream.seed(gh.step_fields(backend, cp), t_seconds=0.0)
    stream.update(gh.step_fields(backend, cp), t_seconds=900.0, dt_seconds=900.0)
    rows, _ = stream.take(900.0)
    xice = cp.asnumpy(drv.fields["xice"]).reshape(-1)
    np.testing.assert_array_equal(cp.asnumpy(rows["icec"]).reshape(-1), xice)
    # the ice after the coupling (mEVP's 0.05 is under the 15 % floor, so open water), not the start's 0.9
    np.testing.assert_allclose(xice, [0.0, 0.6, 0.8], rtol=1e-6)

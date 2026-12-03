"""GFS v17 ozone and stratospheric water-vapour photochemistry (oz_phys_2015 / h2o_phys), experimental, off by default.

The GPU test holds the kernel to the Fortran reference (ccpp-physics 8b1a00854f GFS_photochemistry_run, gfortran,
per-column calls) on real columns of the 60 km case and of the GFS analysis on L127 (tests/data/
gfs_photochem_ref.npz, 8 columns of each category). The full 11,900-column comparison is a separate
receipt of the port, not shipped with the tests.
"""
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from woof.config import RunConfig, validate_run_config
from woof.core import gfs_photochem as gp

FIXTURE = Path(__file__).resolve().parent / "data" / "gfs_photochem_ref.npz"


def cfg(**overrides):
    values = dict(nx=8, ny=8, nz=24, dx=3000., dy=3000., dt=60., ztop=20000., moist=True, mp_physics=6,
                  bl_pbl_physics=901, sf_sfclay_physics=91, sf_surface_physics=2, bldt=0., km_opt=4,
                  run_seconds=60.)
    values.update(overrides)
    return RunConfig(**values)


# The two forcing-file tests read NOAA's ozprdlos and h2o_pltc files, fetched from NOAA's bucket into the cache on first
# use (woof.core.gfs_photochem.verified_forcing): network tests, outside the no-network CPU leg (one stage-1 run
# on a home node failed on a connection reset).
@pytest.mark.network
def test_forcing_files_are_noaas_and_read_as_load_o3prog_reads_them():
    oz = gp.verified_forcing(gp.OZONE_FORCING)
    h2o = gp.verified_forcing(gp.H2O_FORCING)
    assert (oz.ncf, oz.nlat, oz.nlev, oz.ntime) == (6, 71, 53, 12)
    assert (h2o.ncf, h2o.nlat, h2o.nlev, h2o.ntime) == (3, 73, 72, 12)
    assert oz.time.size == 13 and oz.time[0] == 15.5 and oz.time[-1] == 380.5
    assert oz.plog[0] == np.log(100.0 * 1000.0) and np.all(np.diff(oz.plog) < 0)
    assert oz.data.shape == (12, 6, 53, 71)


@pytest.mark.network
@pytest.mark.parametrize("rjday,expect", [
    (142.75, (142.75, 5, 6)), (142.0, (142.0, 5, 6)), (5.25, (370.25, 12, 1)), (360.5, (360.5, 12, 1)),
    (15.5, (15.5, 1, 2)), (349.5, (349.5, 12, 1))])
def test_time_index_is_the_gfs_rule(rjday, expect):
    oz = gp.verified_forcing(gp.OZONE_FORCING)
    used, n1, n2, tx1, tx2 = gp.time_indices(oz, rjday)
    assert (used, n1, n2) == expect
    assert tx2 == 1.0 - tx1


def test_rjday_takes_whole_hours():
    assert gp.gfs_rjday(datetime(2024, 5, 21, 18, 59)) == 142.0 + 18.0 / 24.0
    assert gp.gfs_rjday(datetime(2024, 1, 1, 0)) == 1.0


def test_off_by_default_and_validated():
    c = cfg()
    assert (c.oz_phys_2015, c.h2o_phys, c.gfs_photochem_precision) == (False, False, "double")
    validate_run_config(cfg(oz_phys_2015=True, h2o_phys=True))
    with pytest.raises(ValueError, match="never read"):
        validate_run_config(cfg(gfs_photochem_precision="single"))
    with pytest.raises(ValueError, match="boolean"):
        validate_run_config(cfg(oz_phys_2015="false"))
    with pytest.raises(ValueError, match="one of"):
        validate_run_config(cfg(oz_phys_2015=True, gfs_photochem_precision="half"))


def test_ozone_scalar_is_allocated_transported_and_classified():
    from woof.core.state import DomainState
    from woof.core.moist import extra_moist_species
    from woof.core.device_inventory import state_array_shapes
    from woof.state_serialization_contract import STATE_SERIALIZED_ATTRS
    from woof.io.restart import STATE_REBUILT_ATTRS
    off = DomainState(cfg(), array_module=np)
    on = DomainState(cfg(oz_phys_2015=True), array_module=np)
    assert getattr(off, "o3mr", None) is None
    assert on.o3mr.shape == (24, 8, 8) and np.all(on.o3mr == 0.0)
    assert extra_moist_species(on) == extra_moist_species(off) + ("o3mr",)
    assert state_array_shapes(cfg(oz_phys_2015=True))["o3mr"] == on.o3mr.shape
    assert "o3mr" not in state_array_shapes(cfg())
    assert "o3mr" in STATE_SERIALIZED_ATTRS and "o3mr0" in STATE_REBUILT_ATTRS


def test_column_plan_carries_o3mr_as_a_non_loading_scalar():
    from woof.core.mpas_column_suite import column_physics_plan
    base = dict(mp_physics=6, bl_pbl_physics=901, sf_sfclay_physics=91, sf_surface_physics=2)
    off = column_physics_plan(base)
    on = column_physics_plan(dict(base, oz_phys_2015=True, h2o_phys=True))
    assert on.species == off.species + ("o3mr",)
    assert "o3mr" in on.number_species and "o3mr" not in on.mass_species
    assert on.identity["physics"]["oz_phys_2015"] is True


def test_arw_step_refuses_photochemistry():
    from woof.core.physics import _refuse_photochemistry_off_the_column_seam
    from types import SimpleNamespace
    with pytest.raises(ValueError, match="column seam"):
        _refuse_photochemistry_off_the_column_seam(SimpleNamespace(), cfg(oz_phys_2015=True))
    _refuse_photochemistry_off_the_column_seam(SimpleNamespace(column_seam_photochemistry=True),
                                               cfg(oz_phys_2015=True))
    _refuse_photochemistry_off_the_column_seam(SimpleNamespace(), cfg())


def test_radiation_takes_the_tracer_on_model_layers_only():
    from woof.core.rrtmgp import _prognostic_ozone_vmr, GFS_AMDO3
    clim = np.full(4 * 6, 7.0e-6)
    mmr = np.array([[1e-6, 2e-6, 0.0, 5e-6]] * 4)
    vmr = _prognostic_ozone_vmr(np, clim.copy(), (4, 6), mmr).reshape(4, 6)
    assert np.all(vmr[:, :4] == np.maximum(mmr, 1e-12) * GFS_AMDO3)
    assert np.all(vmr[:, 4:] == 7.0e-6)


@pytest.mark.gpu
@pytest.mark.parametrize("key", ["cols0", "cols0_jan", "cols2"])
def test_kernel_matches_fortran_reference(key):
    cp = pytest.importorskip("cupy")
    from woof.core.kernels import get_kernel
    fx = np.load(FIXTURE)
    dt, rj = fx[f"{key}_meta"]
    lat = fx[f"{key}_lat"]; p, dp, t, o3, q = fx[f"{key}_state"]; ref = fx[f"{key}_ref"]
    nlev, ncol = p.shape
    oz = gp.verified_forcing(gp.OZONE_FORCING); h2o = gp.verified_forcing(gp.H2O_FORCING)
    rj1, n1, n2, tx1, tx2 = gp.time_indices(oz, rj)
    _, m1, m2, hx1, hx2 = gp.time_indices(h2o, rj1)
    assert [n1, n2, m1, m2] == list(fx[f"{key}_months"])
    d = lambda a: cp.asarray(np.ascontiguousarray(a, np.float64))
    outs = [cp.zeros((nlev, ncol), cp.float64) for _ in range(8)]
    f8 = np.float64
    get_kernel("gfs_photochem", "gfs_photochem_d64")((1,), (128,), (
        np.int32(ncol), np.int32(nlev), f8(dt), f8(1.0 / gp.CON_G), f8(gp.H2O_PMAXL), f8(gp.H2O_PRSMAX), d(lat),
        d(p), d(dp), d(t), d(o3), d(q), outs[0], outs[1],
        np.int32(1), d(oz.lat), d(oz.plog), d(oz.data), np.int32(oz.nlat), np.int32(oz.nlev), np.int32(oz.ncf),
        np.int32(n1), np.int32(n2), f8(tx1), f8(tx2),
        np.int32(1), d(h2o.lat), d(h2o.plog), d(h2o.data), np.int32(h2o.nlat), np.int32(h2o.nlev),
        np.int32(h2o.ncf), np.int32(m1), np.int32(m2), f8(hx1), f8(hx2), *outs[2:]))
    got = np.stack([cp.asnumpy(o) for o in outs])
    # To rounding: bitwise on most words; the rest are libm-versus-libdevice log ulps carried through the
    # interpolation weights (bitwise everywhere with one NVRTC build, within 4e-14 of scale with another).
    for i in range(8):
        scale = max(np.abs(ref[i]).max(), 1e-300)
        assert np.abs(got[i] - ref[i]).max() <= 1e-13 * scale, i
    # the state after the step agrees to the last bits of binary64
    assert np.allclose(o3 + dt * got[0], o3 + dt * ref[0], rtol=1e-14, atol=0)
    assert np.allclose(q + dt * got[1], q + dt * ref[1], rtol=1e-14, atol=0)


@pytest.mark.gpu
def test_engine_entry_gives_the_scheme_rates_on_fp32_state():
    """The seam's launch (FP32 state, MPAS dry mixing ratio for vapour) against the reference kernel."""
    cp = pytest.importorskip("cupy")
    fx = np.load(FIXTURE)
    dt, rj = fx["cols2_meta"]
    lat = fx["cols2_lat"]; p, dp, t, o3, q = fx["cols2_state"]; ref = fx["cols2_ref"]
    start = datetime(2024, 5, 21, 0)
    pc = gp.GfsPhotochemistry(latitude_deg=lat, start_time=start, ozone=True, h2o=True)
    r = q / (1.0 - q)
    f4 = lambda a: cp.asarray(np.ascontiguousarray(a, np.float32))
    rate_oz, rate_qv = pc.rates(elapsed_seconds=0.0, dt=dt, pressure=f4(p), dp=f4(dp), temperature=f4(t),
                                ozone=f4(o3), qv=f4(r))
    oz_after = o3.astype(np.float32).astype(np.float64) + dt * cp.asnumpy(rate_oz)
    assert np.max(np.abs(oz_after - (o3 + dt * ref[0])) / np.maximum(np.abs(o3 + dt * ref[0]), 1e-12)) < 1e-5
    rq = cp.asnumpy(rate_qv)
    assert np.all(rq[p >= gp.H2O_PRSMAX] == 0.0)
    assert np.all(np.isfinite(rq)) and np.abs(rq).max() > 0.0

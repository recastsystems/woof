"""Strict numerics computes what WRF computes under the same namelist (3.0.20 seal).

Four 3.0.20 defaults depart from WRF and are fast-only.  Under ``GPUWM_NUMERICS=strict`` (which
``GPUWM_WRF_EXACT=1`` implies) a run takes WRF's value for each:

* the sun: WRF 4.8's radconst (1370 W m-2, circular orbit), not the almanac's 1361 W m-2
  (WRF phys/module_radiation_driver.F radconst);
* the radiation phase: WRF's ``ra_call_offset = 0`` (Registry.EM_COMMON ``ra_call_offset`` default 0;
  module_radiation_driver.F:1127, radiation when ``MOD(itimestep, stepra) == 1 + ra_call_offset``);
* REFL_10CM of CAM 5.1, FAST_SBM, Eta Ferrier and MAD-WRF: WRF's driver hands them no REFL_10CM
  (module_microphysics_driver.F CAMMGMPSCHEME, FAST_KHAIN_LYNN_SHPUND, ETAMPNEW, MADWRF_MP), so it stays 0;
* chemistry under Grell-Freitas or KF-CuP: WRF-Chem runs no grelldrvct for them (chem_driver.F:1146-1148).

CPU only.  Each test fails on b3af1764f9.
"""
from __future__ import annotations

import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from woof import correct_mode, numerics, radiation_phase
from woof.config import ConfigurationRefused, RunConfig, validate_chem_config

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


#: A GPUWM_WRF_EXACT=1 process runs exact physics, which keeps WRF's values in either numerics.
correct_process_only = pytest.mark.skipif(correct_mode.STRICT, reason="an exact process keeps WRF's values")


@pytest.fixture
def strict(monkeypatch):
    monkeypatch.setattr(numerics, "_mode", "strict")


@pytest.fixture
def fast(monkeypatch):
    monkeypatch.setattr(numerics, "_mode", "fast")


def _solar_default(**env) -> str:
    environment = {k: v for k, v in os.environ.items() if k not in ("GPUWM_NUMERICS", "GPUWM_WRF_EXACT")}
    environment.update(env)
    code = ("import dataclasses; from woof.config import RunConfig; "
            "print({f.name: f.default for f in dataclasses.fields(RunConfig)}['solar_generation'])")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=environment,
                         capture_output=True, text=True, timeout=240, check=True)
    return out.stdout.strip().splitlines()[-1]


def test_a_strict_process_runs_wrfs_sun_and_a_fast_one_the_almanacs():
    assert _solar_default(GPUWM_NUMERICS="strict") == "wrf_480"
    assert _solar_default(GPUWM_WRF_EXACT="1") == "wrf_480"
    assert _solar_default(GPUWM_NUMERICS="fast") == "almanac"
    assert _solar_default() == "almanac"


def _hrrr_radiation(**changes):
    # tests/data/hrrr_wrf_v4_1_21.nl: ra_lw_physics = ra_sw_physics = 4, radt = 15, time_step = 20, no ra_call_offset.
    values = dict(nx=8, ny=8, nz=8, dx=3000., dy=3000., dt=20., ztop=20000., run_seconds=3600.,
                  ra_lw_physics=4, ra_sw_physics=4, radt=15.0)
    values.update(changes)
    return RunConfig(**values)


def test_a_strict_run_computes_radiation_on_wrfs_steps(strict):
    # WRF reads no ra_call_offset from this namelist and runs its registry default, 0: radiation on
    # itimestep == 1 or MOD(itimestep, stepra) == 1 + ra_call_offset, stepra = max(nint(radt*60/dt), 1)
    # (module_physics_init.F:2276-2277), the first step of each interval.
    run = radiation_phase.with_default_phase(_hrrr_radiation(), False)
    assert run.ra_call_offset == 0
    assert radiation_phase.unstated_phase({"ra_lw_physics": 4, "ra_sw_physics": 4, "radt": 15.0}) == 0


@correct_process_only
def test_a_fast_run_keeps_the_phase_that_lands_on_output(fast):
    run = radiation_phase.with_default_phase(_hrrr_radiation(), False)
    assert run.ra_call_offset == radiation_phase.LANDS_ON_OUTPUT


class _State:
    def __init__(self, shape):
        self.p = np.full(shape, 50000.0, dtype=np.float32)
        self._refl = np.full(shape, 42.0, dtype=np.float32)

    def scratch(self, shape, name):
        assert name == "refl_10cm" and tuple(shape) == self._refl.shape
        return self._refl


@pytest.mark.parametrize("mp", (11, 30, 95, 96))
def test_strict_reflectivity_of_schemes_wrf_gives_none_is_wrfs_zero(strict, mp):
    from woof.core import moment_refl
    state = _State((3, 2, 2))
    refl = moment_refl.reflectivity(state, SimpleNamespace(mp_physics=mp))
    assert refl is state._refl and not refl.any()


def _chem(**overrides):
    values = dict(nx=12, ny=10, nz=6, dx=3000.0, dy=3000.0, ztop=12000.0, dt=18.0, run_seconds=60.0,
                  chem_sets="tracer_test")
    values.update(overrides)
    return RunConfig(**values)


@pytest.mark.parametrize("scheme", (3, 10))
def test_strict_refuses_grelldrvct_where_wrf_chem_runs_the_schemes_own(strict, scheme):
    with pytest.raises(ConfigurationRefused, match="strict numerics"):
        validate_chem_config(_chem(cu_physics=scheme))
    validate_chem_config(_chem(cu_physics=scheme, chem_conv_tr=0))


def test_strict_keeps_grelldrvct_where_wrf_chem_runs_it(strict):
    validate_chem_config(_chem(cu_physics=1))


@pytest.mark.parametrize("scheme", (3, 10))
def test_fast_drives_grelldrvct_from_every_schemes_rain(fast, scheme):
    validate_chem_config(_chem(cu_physics=scheme))


@pytest.mark.parametrize("frame, wsm6", (("start", False), ("start", True), ("forecast", True)))
def test_strict_reflectivity_keeps_wrfs_melting_term_on_every_frame(strict, frame, wsm6):
    # 3.0.20 left the melting term out of the start frame (a5b2afb221; WDM and Lin f25d7945c2) and out of
    # WSM6's later frames: the 20Z REFL_10CM of the strict HRRR case moved in 33,703 cells.
    from woof.core.refl import refl_melting_for
    assert refl_melting_for(SimpleNamespace(), SimpleNamespace(), frame=frame, wsm6=wsm6) is True


@correct_process_only
def test_fast_start_frame_leaves_the_melting_term_out(fast):
    from woof.core.refl import refl_melting_for
    assert refl_melting_for(SimpleNamespace(), SimpleNamespace(), frame="start") is False


def _hourly(**changes):
    values = dict(nwp_diagnostics=1, gsd_diagnostics=0, do_radar_ref=0, mp_physics=28)
    values.update(changes)
    return SimpleNamespace(**values)


def test_strict_hourly_maxima_keep_wrfs_window_and_radar_gate(strict):
    # aa13a0bebd: WRF computes REFL_10CM only with do_radar_ref = 1 (module_mp_thompson.F:1450) and W_MEAN as
    # a sum over idump (module_diag_nwp.F:360-363).
    from woof.core import nwp_diagnostics
    assert nwp_diagnostics.native_window() is True
    assert nwp_diagnostics.hourly_reflectivity_due(_hourly()) is False
    assert nwp_diagnostics.hourly_reflectivity_due(_hourly(do_radar_ref=1)) is True


def test_fast_hourly_maxima_see_every_step(fast, monkeypatch):
    monkeypatch.delenv("GPUWM_WRF_EXACT", raising=False)
    from woof.core import nwp_diagnostics
    from woof import wrf_exact
    assert nwp_diagnostics.native_window() is bool(wrf_exact.ENABLED)
    assert nwp_diagnostics.hourly_reflectivity_due(_hourly()) is True


def test_strict_keeps_the_zero_hail_size_wrfs_switch_writes(strict):
    """WRF's nwp_diagnostics = 1 has no hail row for P3 (module_diag_nwp.F:704, commented out): strict adds none."""
    from woof.core.hail import _native_owns_psd
    state = SimpleNamespace(_native_nwp_prepared=True)
    assert _native_owns_psd(state, SimpleNamespace(mp_physics=50))


@correct_process_only
def test_fast_fills_the_hail_size_wrfs_switch_lacks(fast):
    from woof.core.hail import _native_owns_psd
    state = SimpleNamespace(_native_nwp_prepared=True)
    assert not _native_owns_psd(state, SimpleNamespace(mp_physics=50))
    assert _native_owns_psd(state, SimpleNamespace(mp_physics=8))


def _adaptive_node():
    return SimpleNamespace(cfg=SimpleNamespace(run=RunConfig(nx=8, ny=8, nz=8, dx=3000.0, dy=3000.0, ztop=2.0e4,
                                                                  dt=15.0, run_seconds=3600.0, ra_call_offset=-1)))


def test_strict_on_the_adaptive_clock_ignores_a_stated_radiation_offset(strict):
    """module_radiation_driver.F:1127 reads ra_call_offset only where doing_adapt_dt is false."""
    from woof.core.adaptive_clock import _radiation_ends_its_interval
    assert not _radiation_ends_its_interval(_adaptive_node())


@correct_process_only
def test_fast_on_the_adaptive_clock_takes_the_radiation_offset(fast):
    from woof.core.adaptive_clock import _radiation_ends_its_interval
    assert _radiation_ends_its_interval(_adaptive_node())

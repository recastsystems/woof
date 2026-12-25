"""WRF's diffusive upper damping layer (damp_opt = 1) runs.

The defect: a WRF namelist with damp_opt = 1 was refused ("not implemented
here"), and so was damp_opt = 2 with no word of why.  damp_opt = 1 now runs
WRF's cal_dampkm on the coefficients of diff_opt = 1 (km_opt 2 or 4) and of
diff_opt = 2 (km_opt 1 to 5), before their boundary rows, as WRF's
calculate_km_kh does.  diff_opt = 2 with km_opt 4, 1 and 5 stayed refused
after 3.0.20's first cut: km_opt = 4 there keeps smag2d_km's vertical pair
(xkmv = xkmh, xkhv = 0) apart so the layer raises it by its own amount,
km_opt = 1 raises its constant arrays, and km_opt = 5 raises its own.  damp_opt = 2 relaxes toward an idealised sounding's base
state, which real.exe never writes, and the refusal now says so.
"""
from __future__ import annotations

import dataclasses
import os
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu
from woof.config import ConfigurationRefused, RunConfig, diffusive_damping_refusal


def _cfg(**changes):
    base = dict(nx=12, ny=10, nz=30, dx=3000., dy=3000., dt=18., ztop=16000.,
                diff_opt=1, km_opt=4, damp_opt=1, zdamp=5000., dampcoef=0.05,
                run_seconds=3600.)
    base.update(changes)
    return RunConfig(**base)


def test_damp_opt_1_is_accepted_with_a_mixing_scheme_that_computes_coefficients():
    for diff_opt, km_opt in ((1, 4), (1, 2), (2, 1), (2, 2), (2, 3), (2, 4), (2, 5)):
        assert diffusive_damping_refusal(_cfg(diff_opt=diff_opt, km_opt=km_opt)) is None


def test_damp_opt_1_without_coefficients_to_raise_says_what_runs():
    why = diffusive_damping_refusal(_cfg(diff_opt=0, km_opt=4))
    assert "does nothing" in why and "damp_opt = 3" in why
    why = diffusive_damping_refusal(_cfg(diff_opt=2, km_opt=0))
    assert "computes none to raise" in why and "km_opt 1 to 5" in why
    assert diffusive_damping_refusal(_cfg(damp_opt=3, diff_opt=0)) is None


def test_the_selector_takes_1_and_names_why_2_cannot_run():
    from woof.config import _DYNAMICS_CHOICES
    allowed, wanted = _DYNAMICS_CHOICES["damp_opt"]
    assert allowed == (0, 1, 3)
    assert "real.exe never writes" in wanted and "u_base" in wanted


def test_a_wrf_namelist_with_damp_opt_1_imports(tmp_path):
    from tests.test_namelist_import import INPUT_TEXT, _pair
    from woof.namelist_import import import_namelists
    inp = (INPUT_TEXT.replace(" diff_opt = 2, 2,\n", " diff_opt = 1, 1,\n")
           .replace(" damp_opt = 3,\n", " damp_opt = 1,\n")
           .replace(" dampcoef = 0.2, 0.2,\n", " dampcoef = 0.01, 0.01,\n"))
    toml_text, _ = import_namelists(*_pair(tmp_path, inp=inp))
    assert "damp_opt = 1" in toml_text


def cal_dampkm_reference(php, phb, msft, xk, *, dx, dy, dt, dampcoef, zdamp, columns):
    """WRF v4.7.1 cal_dampkm and compute_diff_metrics, in float32, column by column."""
    f = np.float32
    xk = [a.copy() for a in xk]
    nzp1, ny, nx = php.shape
    nz = nzp1 - 1
    phb3 = phb if phb.ndim == 3 else np.broadcast_to(phb[:, None, None], php.shape)
    i0, i1, j0, j1 = columns
    degrad90 = f(f(3.1415926) / f(180.)) * f(90.)
    for j in range(j0, j1 + 1):
        for i in range(i0, i1 + 1):
            z = [f(f(php[k, j, i] + phb3[k, j, i]) / f(9.81)) for k in range(nzp1)]
            ds = min(f(f(dx) / msft[j, i]), f(f(dy) / msft[j, i]))
            kmmax = f(f(ds * ds) / f(dt))
            deltaz = f(0.)
            for k in range(nz - 1, -1, -1):
                rdzw = f(f(1.) / f(z[k + 1] - z[k]))
                if k == nz - 1:
                    deltaz = f(f(0.5) * f(f(1.) / rdzw))
                else:
                    rdz = f(f(2.) / f(z[1] - z[0])) if k == 0 else f(f(2.) / f(z[k + 1] - z[k - 1]))
                    deltaz = f(deltaz + f(f(1.) / rdz))
                dz = f(f(1.) / rdzw)
                kmmvmax = f(f(dz * dz) / f(dt))
                tmp = min(f(deltaz / f(zdamp)), f(1.))
                c = f(np.cos(f(degrad90 * tmp)))
                dampk = f(f(f(c * c) * kmmax) * f(dampcoef))
                dampkv = min(f(f(f(c * c) * kmmvmax) * f(dampcoef)), dampk)
                for n, value in enumerate((dampk, dampk, dampkv, dampkv)):
                    xk[n][k, j, i] = max(xk[n][k, j, i], value)
    return xk


@requires_gpu
@pytest.mark.gpu
def test_the_kernel_is_wrfs_cal_dampkm_column_for_column():
    import cupy as cp
    from woof.core.dycore import damp_layer_columns, launch_wrf_cal_dampkm
    rng = np.random.default_rng(7)
    nz, ny, nx = 30, 13, 17
    eta = np.linspace(0., 1., nz + 1, dtype=np.float32) ** 1.3
    hgt = (400. + 300. * rng.random((ny, nx))).astype(np.float32)
    phb = ((hgt[None] + eta[:, None, None] * (16000. - hgt[None])) * 9.81).astype(np.float32)
    php = (rng.standard_normal(phb.shape) * 20.).astype(np.float32)
    msft = (1. + .05 * rng.random((ny, nx))).astype(np.float32)
    xk = [(rng.random((nz, ny, nx)) * scale).astype(np.float32) for scale in (300., 900., 5., 0.)]
    cfg = SimpleNamespace(dx=3000., dy=3000., dt=18., dampcoef=.05, zdamp=6000.,
                          specified=True, nested=False, spec_bdy_width=5)
    columns = damp_layer_columns(cfg, ny, nx)
    assert columns == (4, nx - 5, 4, ny - 5)
    expected = cal_dampkm_reference(php, phb, msft, xk, dx=3000., dy=3000., dt=18., dampcoef=.05,
                                    zdamp=6000., columns=columns)
    state = SimpleNamespace(php=cp.asarray(php), phb=cp.asarray(phb), msft=cp.asarray(msft))
    device = [cp.asarray(a) for a in xk]
    launch_wrf_cal_dampkm(state, cfg, *device, time_t=False)
    for name, got, want, before in zip(("xkmh", "xkhh", "xkmv", "xkhv"), device, expected, xk):
        got = got.get()
        # cosf and fused multiply-adds against NumPy's cos: round-off of one unit in the layer's
        # depth fraction, so measured against the layer's largest value where cos^2 nears zero.
        np.testing.assert_allclose(got, want, rtol=2.e-5, atol=1.e-6 * float(np.abs(want).max()),
                                   err_msg=name)
        # Outside the layer's columns nothing moves; inside, the top level was raised.
        i0, i1, j0, j1 = columns
        mask = np.ones(got.shape[1:], bool); mask[j0:j1 + 1, i0:i1 + 1] = False
        assert np.array_equal(got[:, mask], before[:, mask]), name
        assert np.all(got[-1, j0:j1 + 1, i0:i1 + 1] > before[-1, j0:j1 + 1, i0:i1 + 1]), name
    # 3 km cells, an 18 s step, dampcoef 0.05: the top horizontal K is about 0.05 * 3000^2/18.
    top = expected[0][-1, columns[2]:columns[3] + 1, columns[0]:columns[1] + 1]
    assert 2.e4 < float(top.max()) < 2.6e4


def _wave_state(cfg):
    import cupy as cp
    from woof.core.grid import make_base_state, make_vertical_coord
    from woof.core.moist import init_moist_balanced
    coord = make_vertical_coord(cfg.nz, stretch=2.0)
    base = make_base_state(coord, lambda z: 300. + .004 * np.asarray(z), p_surf=cfg.p_surf, ztop=cfg.ztop)
    state = init_moist_balanced(cfg, coord, base, lambda z: .01 * np.exp(-np.asarray(z) / 2400.))
    x = np.arange(cfg.nx + 1, dtype=np.float32)
    wave = (10. + 6. * np.sin(2. * np.pi * x / 6.)).astype(np.float32)
    state.u[...] = cp.asarray(np.broadcast_to(wave, state.u.shape))
    return state


@requires_gpu
@pytest.mark.gpu
def test_a_forecast_step_with_the_layer_smooths_the_top_and_stays_finite():
    import cupy as cp
    from woof.core.dycore import step
    common = dict(nx=24, ny=8, nz=30, dx=3000., dy=3000., dt=12., ztop=16000., time_step_sound=4,
                  moist=True, mp_physics=0, diff_opt=1, km_opt=4, zdamp=6000., dampcoef=.05,
                  run_seconds=60.)
    undamped_cfg, damped_cfg = RunConfig(**common, damp_opt=0), RunConfig(**common, damp_opt=1)
    undamped, damped = _wave_state(undamped_cfg), _wave_state(damped_cfg)
    for _ in range(5):
        step(undamped, undamped_cfg); step(damped, damped_cfg)
    for name in ("u", "v", "w", "thp"):
        assert bool(cp.isfinite(getattr(damped, name)).all()), name
    # The wave's spread along x, top level and lowest levels.
    top = lambda s: float(cp.std(s.u[-1, :, :], axis=-1).mean())
    low = lambda s: float(cp.std(s.u[:5, :, :], axis=-1).mean())
    print(f"top {top(damped):.4f} against {top(undamped):.4f}; low {low(damped):.4f} against {low(undamped):.4f}")
    assert top(damped) < 0.98 * top(undamped)
    assert low(damped) == pytest.approx(low(undamped), rel=1.e-2)


def test_constant_k_with_zero_constants_still_runs_its_package_under_the_layer():
    """WRF's calculate_km_kh calls cal_dampkm whatever khdif and kvdif are."""
    from woof.config import constant_k_mixing_active, wrf_mixing_package_active
    quiet = _cfg(diff_opt=2, km_opt=1, khdif=0., kvdif=0., bl_pbl_physics=1, damp_opt=3)
    assert not constant_k_mixing_active(quiet)
    damped = dataclasses.replace(quiet, damp_opt=1)
    assert constant_k_mixing_active(damped) and wrf_mixing_package_active(damped)


def test_the_vertical_pair_of_km_opt_4_is_planned_under_the_layer():
    from woof.core.preflight import scratch_slot_registry
    slots = scratch_slot_registry(_cfg(diff_opt=2, km_opt=4, bl_pbl_physics=1))
    assert {"smag_kmv", "smag_khv"} <= set(slots)
    assert not {"smag_kmv", "smag_khv"} & set(
        scratch_slot_registry(_cfg(diff_opt=2, km_opt=4, bl_pbl_physics=1, damp_opt=3)))


def test_the_fused_mixing_and_the_batched_members_decline_the_layer():
    from woof.core.arwen_plus import holds
    from woof.ensemble.batch_mixing import workspace_specs
    from woof.ensemble.batch_state import BatchStateUnsupported
    damped = _cfg(diff_opt=2, km_opt=4, bl_pbl_physics=1)
    assert holds("ARWEN_PLUS_MIXING", dataclasses.replace(damped, damp_opt=3))
    assert not holds("ARWEN_PLUS_MIXING", damped)
    with pytest.raises(BatchStateUnsupported, match="damp_opt = 1"):
        workspace_specs(damped)


@requires_gpu
@pytest.mark.gpu
def test_km_opt_4_on_metric_mixing_raises_its_vertical_pair_as_wrf():
    """smag2d_km, then cal_dampkm on xkmh, xkhh and the pair (xkmh, 0), against the column reference."""
    import cupy as cp
    from woof.core.dycore import damp_layer_columns, launch_wrf_smag2d_km
    common = dict(nx=24, ny=10, nz=30, dx=3000., dy=3000., dt=12., ztop=16000., time_step_sound=4,
                  moist=True, mp_physics=0, diff_opt=2, km_opt=4, zdamp=6000., dampcoef=.05,
                  run_seconds=60.)
    plain_cfg, damped_cfg = RunConfig(**common, damp_opt=0), RunConfig(**common, damp_opt=1)
    state = _wave_state(damped_cfg)
    shape = state.p.shape
    km0, kh0 = cp.zeros(shape, cp.float32), cp.zeros(shape, cp.float32)
    launch_wrf_smag2d_km(state, plain_cfg, km0, kh0, time_t=False)
    km0, kh0 = km0.get(), kh0.get()
    assert km0[-1].max() > 0.
    km, kh = cp.zeros(shape, cp.float32), cp.zeros(shape, cp.float32)
    launch_wrf_smag2d_km(state, damped_cfg, km, kh, time_t=False)
    kmv, khv = state.scratch(shape, "smag_kmv").get(), state.scratch(shape, "smag_khv").get()
    host = lambda a: np.ascontiguousarray(cp.asnumpy(a))
    expected = cal_dampkm_reference(
        host(state.php), host(state.phb), host(state.msft), [km0, kh0, km0, np.zeros_like(km0)],
        dx=3000., dy=3000., dt=12., dampcoef=.05, zdamp=6000.,
        columns=damp_layer_columns(damped_cfg, shape[1], shape[2]))
    for name, got, want in zip(("xkmh", "xkhh", "xkmv", "xkhv"), (km.get(), kh.get(), kmv, khv), expected):
        np.testing.assert_allclose(got, want, rtol=2.e-5, atol=1.e-6 * float(np.abs(want).max()),
                                   err_msg=name)
    # The vertical pair is raised by less than the horizontal one near the top.  Below the layer
    # WRF's single-precision cos(90 deg) is -4.4e-8, not 0, so its floor there is cos^2 = 1.9e-15
    # of the top's: smag2d_km's xkmv stands, and xkhv = 0 becomes that floor (about 1e-14 m2/s).
    assert np.all(kmv[-1] < km.get()[-1]) and np.all(khv[-1] > 0.)
    assert np.array_equal(kmv[0], km0[0]) and float(khv[0].max()) < 1e-12 * float(khv[-1].min())


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("closure", [
    dict(km_opt=4, bl_pbl_physics=0, sf_sfclay_physics=0),
    dict(km_opt=1, khdif=0., kvdif=0., bl_pbl_physics=0, sf_sfclay_physics=0),
    dict(km_opt=5, bl_pbl_physics=0, sf_sfclay_physics=0),
], ids=["km4", "km1-zero", "km5"])
def test_metric_mixing_with_the_layer_smooths_the_top_and_stays_finite(closure):
    import cupy as cp
    from woof.core.dycore import step
    common = dict(nx=24, ny=8, nz=30, dx=3000., dy=3000., dt=12., ztop=16000., time_step_sound=4,
                  moist=True, mp_physics=0, diff_opt=2, zdamp=6000., dampcoef=.05,
                  run_seconds=60.) | closure
    undamped_cfg, damped_cfg = RunConfig(**common, damp_opt=0), RunConfig(**common, damp_opt=1)
    undamped, damped = _wave_state(undamped_cfg), _wave_state(damped_cfg)
    for _ in range(5):
        step(undamped, undamped_cfg); step(damped, damped_cfg)
    for name in ("u", "v", "w", "thp"):
        assert bool(cp.isfinite(getattr(damped, name)).all()), name
    top = lambda s: float(cp.std(s.u[-1, :, :], axis=-1).mean())
    low = lambda s: float(cp.std(s.u[:5, :, :], axis=-1).mean())
    print(f"{closure}: top {top(damped):.4f} against {top(undamped):.4f}; "
          f"low {low(damped):.4f} against {low(undamped):.4f}")
    assert top(damped) < 0.98 * top(undamped)
    assert low(damped) == pytest.approx(low(undamped), rel=1.e-2)

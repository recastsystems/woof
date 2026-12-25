"""Vapor relaxation at the mass paired with the captured mixing ratio."""
from dataclasses import asdict, replace
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu


def _config():
    from woof.config import RunConfig
    return RunConfig(nx=24, ny=20, nz=6, dx=3000., dy=3000., ztop=12000.,
                     dt=15., run_seconds=3600., moist=True, specified=True,
                     spec_zone=1, relax_zone=4, spec_bdy_width=5)


def test_relaxation_mass_is_explicit_and_binds_only_when_selected():
    from woof.config import ConfigurationRefused, _validate_dynamics_coefficients
    from woof.io.restart import configuration_echo

    cfg = _config()
    assert cfg.qv_relaxation_mass == "standard"
    assert "qv_relaxation_mass" not in configuration_echo(cfg)
    selected = replace(cfg, qv_relaxation_mass="step_start")
    _validate_dynamics_coefficients(selected)
    assert configuration_echo(selected)["qv_relaxation_mass"] == "step_start"
    with pytest.raises(ConfigurationRefused, match="qv_relaxation_mass"):
        _validate_dynamics_coefficients(replace(cfg, qv_relaxation_mass="typo"))


def test_the_wrf_input_door_takes_the_key_by_name(monkeypatch, tmp_path):
    """And the run command's own switch hands it over as the same selector."""
    from woof import cli, wrfinput_forecast

    assert wrfinput_forecast.parse_scheme_selectors(
        ["qv_relaxation_mass=step_start"]) == {"qv_relaxation_mass": "step_start"}
    seen = {}
    monkeypatch.setattr(wrfinput_forecast, "run_wrf_forecast", lambda *a, **k: seen.update(k) or 0)
    cli.main(["run", "--wrfinput", str(tmp_path), "--outdir", str(tmp_path / "out"), "--qv-relaxation-mass", "step_start"])
    assert seen["scheme_selectors"] == {"qv_relaxation_mass": "step_start"}


@requires_gpu
@pytest.mark.gpu
def test_later_acoustic_mass_cannot_create_a_step_start_vapor_source():
    import cupy as cp
    from woof.core.grid import make_base_state, make_vertical_coord
    from woof.core.state import init_at_rest
    from woof.ingest import lateral_bc as lbc

    cfg = _config()
    coord = make_vertical_coord(cfg.nz)
    base = make_base_state(coord, lambda z: np.full_like(z, 300.),
                           cfg.p_surf, cfg.ztop)
    state = init_at_rest(cfg, coord, base)
    state.qv.fill(1 / 128)
    state.qv0[...] = state.qv
    state.mup0[...] = state.mup
    initial = dict(lbc.domain_boundary_snapshot(state))
    final = {**initial, "qv": initial["qv"] + 60.}
    bdy = lbc.build_lateral_boundaries([initial, final], [0., 60.],
        spec_bdy_width=5, spec_zone=1, relax_zone=4)
    lbc.attach_lateral_boundaries(state, bdy)
    selected = SimpleNamespace(**{**asdict(cfg), "qv_relaxation_mass": "step_start"})

    def capture(settings, source=None):
        out = cp.zeros_like(state.qv)
        lbc.apply_state_scalar_lateral_boundary(
            state, settings, "qv", out, source_field=source)
        return cp.asnumpy(out)

    original = capture(cfg)
    np.testing.assert_allclose(original[:, 0, :], 1.)
    np.testing.assert_allclose(original[:, 1:4, 8], 0., atol=1.e-6)
    state.mup += cp.float32(512.)
    live = capture(cfg)
    assert abs(live[0, 1, 8]) > .01
    np.testing.assert_array_equal(live[:, 0], original[:, 0])
    np.testing.assert_array_equal(capture(selected), original)
    # A genuine vapor departure still relaxes, and matches an explicit
    # time-t capture even after the live state has changed.
    state.qv0 *= cp.float32(.75)
    adjusted = capture(selected)
    assert adjusted[0, 1, 8] > 0.
    np.testing.assert_array_equal(adjusted, capture(cfg, state.qv0))
    np.testing.assert_array_equal(adjusted[:, 4:-4, 4:-4], 0.)

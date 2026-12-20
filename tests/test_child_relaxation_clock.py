"""Check explicit child relaxation times against the selected dynamics step."""

import pytest

from woof.offline_child import reset_resolution_notices, resolve_child_run_config


@pytest.fixture(autouse=True)
def reset_notices():
    reset_resolution_notices()
    yield
    reset_resolution_notices()


def _config(tmp_path, dt, tau):
    path = tmp_path / "child.toml"
    path.write_text(f"""[grid]
nx = 48
ny = 80
nz = 49
dx = 3000.0
dy = 3000.0
ztop = 20000.0

[run]
dt = {dt}
run_seconds = 1800.0
output_interval_s = 300.0
grid_id = 2
specified = true
spec_zone = 1
relax_zone = 4
spec_bdy_width = 5
relax_timescale_s = {tau}
""", encoding="utf-8")
    return path


@pytest.mark.parametrize("dt, tau", [(12.0, 16.0), (6.0, 10.0)])
def test_stiff_child_relaxation_warns_once_and_preserves_input(
        tmp_path, capsys, dt, tau):
    path = _config(tmp_path, dt, tau)
    for _ in range(2):
        cfg = resolve_child_run_config(path)
        assert cfg.relax_timescale_s == tau
        assert cfg.dt == dt
    first = capsys.readouterr().err
    assert first.count(f"relax_timescale_s = {tau:g} ") == 1
    assert f"dt = {dt:g} " in first
    assert "relax_timescale_s = 0" in first
    reset_resolution_notices()
    resolve_child_run_config(path)
    assert capsys.readouterr().err == first


@pytest.mark.parametrize("dt, tau", [(12.0, 0.0), (12.0, 150.0),
                                     (6.0, 16.0), (10.0, 18.0)])
def test_step_law_and_nonreversing_center_are_quiet(tmp_path, capsys, dt, tau):
    assert resolve_child_run_config(_config(tmp_path, dt, tau)).dt == dt
    assert "relax_timescale_s" not in capsys.readouterr().err

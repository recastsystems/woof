import pytest
from woof.config import RunConfig
from woof.io import restart


def config():
    return RunConfig(nx=8, ny=8, nz=8, dx=9000, dy=9000,
                     ztop=12000, dt=10, run_seconds=20)


def test_current_writer_echo_is_readable_at_default_lower_boundary():
    cfg = config()
    restart._require_config_match(restart.configuration_echo(cfg), cfg, "current.npz")


def test_current_reader_tells_a_fixed_step_change_and_keeps_the_rest_of_the_identity(capsys):
    """A fixed-step run goes on at another step (4e21e61e8b); the step is told, the rest still binds."""
    cfg = config()
    echo = restart.configuration_echo(cfg)
    echo["dt"] = cfg.dt * 2
    restart._require_config_match(echo, cfg, "different.npz")
    assert "dt 20 -> 10" in capsys.readouterr().err.replace("20.0", "20").replace("10.0", "10")
    echo = restart.configuration_echo(cfg)
    echo["nz"] = cfg.nz + 1
    with pytest.raises(restart.RestartMismatchError, match="nz"):
        restart._require_config_match(echo, cfg, "different.npz")

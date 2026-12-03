"""Stock WRF go routing preserves clocks, checkpoints and ensemble admission.

The door these pin is ``woof go --wrfinput DIR`` (woof.wrfinput_go.launch,
where go_cli's ``_go_wrfinput_main`` moved): what a user types reaches the
WRF-input runner unchanged, a one-trajectory directory cannot be fanned out
to members, and a native-input directory and a CONFIG cannot both own the
domains.
"""
from pathlib import Path
from types import SimpleNamespace

import pytest

from woof.go_cli import GoRefusal


def _go(*argv):
    """The arguments ``woof go`` parses for ``argv``: the real front door."""
    from woof.cli import build_parser

    return build_parser(go_only=True).parse_args(["go", *argv])


_RUN = ("--wrfinput", "native", "--outdir", "result", "--run-stamp", "off",
        "--run-seconds", "10800", "--restart", "resume.nc", "--benchmark",
        "--allow-shared-gpu", "--products", "none",
        "--checkpoint-at", "2024-05-25_19:00:00")


@pytest.fixture
def runner(monkeypatch):
    """Stand in for the input read and the forecast; record what it gets."""
    import woof.wrfinput_forecast as worker
    from woof import wrfinput_go

    received = {}

    def run(source, out, **kw):
        received.update(source=source, out=out, **kw)
        return 0

    monkeypatch.setattr(worker, "run_wrf_forecast", run)
    monkeypatch.setattr(wrfinput_go, "_resolve_inputs", lambda directory, args:
                        SimpleNamespace(experiment=SimpleNamespace(start_time=None)))
    return received


def test_stock_go_preserves_run_arguments(runner):
    from woof.wrfinput_go import launch

    args = _go(*_RUN)
    assert launch(args) == 0
    assert runner == dict(
        source=Path("native"), out=Path("result"), run_seconds=10800.0,
        restart=Path("resume.nc"), benchmark=True, allow_shared_gpu=True,
        exclusive_gpu=True, render_products="none",
        checkpoint_at="2024-05-25_19:00:00")


def test_native_one_trajectory_cannot_duplicate_ensemble_members(runner):
    from woof.wrfinput_go import launch

    with pytest.raises(ValueError, match="members|member"):
        launch(_go(*_RUN, "--members", "2"))
    assert runner == {}


def test_native_restart_is_forwarded(runner):
    from woof.wrfinput_go import launch

    launch(_go(*_RUN, "--restart-from", "wrfrst_d01"))
    assert runner["restart_from"] == Path("wrfrst_d01")


def test_native_and_config_domain_owners_cannot_mix(runner):
    from woof.wrfinput_go import launch

    args = _go(*_RUN)
    args.config = Path("other.toml")
    with pytest.raises(GoRefusal, match="CONFIG"):
        launch(args)
    assert runner == {}

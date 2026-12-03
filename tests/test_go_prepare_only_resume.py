"""`woof go CONFIG --prepare-only`, then `woof go CONFIG`, into one --outdir.

The 3.0.8 usability round found the documented two-step broken on its second
step: `woof go run.toml --prepare-only --outdir out --run-stamp off` and then
`woof go run.toml --outdir out --run-stamp off` was refused ("out/authority
already exists"), and the GFS route printed no next command after its
preparation while another route did.  These hold the fix: every
--prepare-only route ends in one place that records the preparation and names
the next command, and the next launch of the same configuration into the same
folder forecasts that preparation; another configuration there is refused by
name.

CPU-only: every stage process is doubled, as in test_go_chain_events.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import woof.capabilities as capabilities
import woof.go_cli as go_cli
from woof import runplan
from woof.cli import main
from test_go_chain import _a_card_whose_free_vram_this_file_decides  # noqa: F401  (fixture)
from test_go_chain_events import (  # noqa: F401  (fixtures)
    _a_gpu_runtime_this_file_decides, _a_renderer_catalog_this_file_decides,
    _run_a_chain, gfs_config, staged_geog)
from test_go_prepare_only import _hrrr_config


class _Launched(Exception):
    """The second step reached a launch; ``args`` is what it was handed."""

    def __init__(self, args, plan_config):
        super().__init__("launched")
        self.launch, self.plan_config = args, plan_config


def _capture_launch(monkeypatch):
    def registered(args, *, config, payload, plan_config=None):
        raise _Launched(args, plan_config)

    def chain(*_args, **_kwargs):
        raise AssertionError("the second step ran the whole chain again")

    monkeypatch.setattr(go_cli, "_registered_launch", registered)
    monkeypatch.setattr(go_cli, "_go_prepared_main", chain)
    monkeypatch.setattr(capabilities, "require_for_command", lambda *a, **k: None)
    monkeypatch.setattr(go_cli, "_require_forecast_device", lambda: None)


def _second_step(argv):
    try:
        main(["go", *argv])
    except _Launched as launched:
        return launched
    raise AssertionError("the second step launched nothing")


def _gfs_prepare_only(tmp_path, monkeypatch, gfs_config, staged_geog, *stamp):
    rc, root = _run_a_chain(tmp_path, monkeypatch, gfs_config, staged_geog,
                            early_render=False,
                            extra_argv=("--prepare-only", *stamp))
    assert rc == 0
    return tmp_path / "go", root


def test_the_gfs_route_names_the_next_command_and_the_next_go_resumes(
        tmp_path, monkeypatch, gfs_config, staged_geog, capsys):
    out, root = _gfs_prepare_only(tmp_path, monkeypatch, gfs_config,
                                  staged_geog, "--run-stamp", "off")
    said = capsys.readouterr()
    assert json.loads(said.out.strip().splitlines()[-1])["status"] == "PREPARED"
    # The next command is the same launch without --prepare-only.
    assert "next:" in said.err
    command = said.err.split("next:", 1)[1].strip().splitlines()[0]
    assert command.startswith("woof go ")
    assert "--prepare-only" not in command
    assert "--run-stamp off" in command and str(out).replace("\\", "/") in command
    assert root == out and (out / go_cli.PREPARE_ONLY_RECORD).is_file()

    _capture_launch(monkeypatch)
    launched = _second_step([str(gfs_config), "--outdir", str(out),
                             "--geog-root", str(staged_geog), "--run-stamp", "off"])
    assert Path(launched.launch.prepared_root) == (out / "prepared").resolve()
    # A fresh folder beside the preparation, never the bundle's own.
    assert Path(launched.launch.outdir) == out / go_cli.RESUMED_FORECAST_DIR
    assert "resuming the --prepare-only preparation" in capsys.readouterr().out


def test_a_stamped_preparation_is_resumed_from_the_case_folder(
        tmp_path, monkeypatch, gfs_config, staged_geog, capsys):
    out, root = _gfs_prepare_only(tmp_path, monkeypatch, gfs_config, staged_geog)
    capsys.readouterr()
    assert root.parent == out and root.name.startswith("run-")
    _capture_launch(monkeypatch)
    launched = _second_step([str(gfs_config), "--outdir", str(out),
                             "--geog-root", str(staged_geog)])
    assert Path(launched.launch.prepared_root) == (root / "prepared").resolve()
    assert Path(launched.launch.outdir) == root / go_cli.RESUMED_FORECAST_DIR


def test_another_configuration_in_that_folder_is_refused_by_name(
        tmp_path, monkeypatch, gfs_config, staged_geog, capsys):
    out, _root = _gfs_prepare_only(tmp_path, monkeypatch, gfs_config,
                                   staged_geog, "--run-stamp", "off")
    capsys.readouterr()
    other = tmp_path / "other.toml"
    other.write_text(Path(gfs_config).read_text(encoding="utf-8")
                     + "\n# edited after the preparation\n", encoding="utf-8")
    _capture_launch(monkeypatch)
    rc = main(["go", str(other), "--outdir", str(out),
               "--geog-root", str(staged_geog), "--run-stamp", "off"])
    err = capsys.readouterr().err
    assert rc != 0
    assert "holds the --prepare-only preparation of" in err
    assert "is not that configuration" in err


def test_a_preparation_a_forecast_has_used_is_not_resumed_again(
        tmp_path, monkeypatch, gfs_config, staged_geog, capsys):
    out, root = _gfs_prepare_only(tmp_path, monkeypatch, gfs_config, staged_geog)
    capsys.readouterr()
    (root / go_cli.RESUMED_FORECAST_DIR).mkdir()
    _capture_launch(monkeypatch)
    monkeypatch.setattr(go_cli, "_go_prepared_main",
                        lambda args, **_k: (_ for _ in ()).throw(
                            _Launched(args, None)))
    launched = _second_step([str(gfs_config), "--outdir", str(out),
                             "--geog-root", str(staged_geog)])
    # The ordinary chain, in a new run folder of its own.
    assert getattr(launched.launch,"prepared_root", None) is None


def test_the_native_source_route_ends_in_the_same_place(tmp_path, monkeypatch, capsys):
    """The HRRR (and staged) route's --prepare-only: same record, same next step."""

    monkeypatch.setenv("GPUWM_NO_LOCAL_GPU", "1")

    def chain(plan, *, config_path, exp, observer, run_dir, prepare_only):
        prepared = run_dir / "chain" / "prep"
        prepared.mkdir(parents=True)
        return {"prepared_root": str(prepared), "experiment_config": str(config_path),
                "wps_namelist": None, "forecast_started": False}

    monkeypatch.setattr(runplan, "_hrrr_chain", chain)
    config = _hrrr_config(tmp_path)
    out = tmp_path / "out"
    assert main(["go", str(config), "--prepare-only", "--outdir", str(out),
                 "--run-stamp", "off"]) == 0
    said = capsys.readouterr()
    assert json.loads(said.out.strip().splitlines()[-1])["status"] == "PREPARED"
    assert "next:" in said.err and "--prepare-only" not in said.err.split("next:", 1)[1]

    _capture_launch(monkeypatch)
    launched = _second_step([str(config), "--outdir", str(out), "--run-stamp", "off"])
    assert Path(launched.launch.prepared_root) == (out / "chain" / "prep").resolve()
    assert Path(launched.launch.outdir) == out / go_cli.RESUMED_FORECAST_DIR
    assert launched.plan_config == config.resolve()


def test_a_preparation_a_chain_hosts_names_no_second_next_step(tmp_path, monkeypatch, capsys):
    """Under `woof go --prepare-only` the staged route's preparer printed its own
    `woof sim` handoff beside the chain's; the chain names the one next command."""

    from types import SimpleNamespace

    from woof import prep_output, stage_cli

    args = SimpleNamespace(output_root=str(tmp_path / "prepared"), explain=False)
    monkeypatch.setattr(prep_output, "forecast_command", lambda _args: "woof sim PREPARED")
    monkeypatch.setattr(stage_cli, "missing_forecast_runners", lambda: [])
    assert prep_output.run_preparation(args, lambda: 0) == 0
    assert "Run the forecast" in capsys.readouterr().out
    with prep_output.hosted_by_chain():
        assert prep_output.run_preparation(args, lambda: 0) == 0
    said = capsys.readouterr().out
    assert "prep: complete" in said and "Run the forecast" not in said


@pytest.mark.parametrize("flag", ["--prepared-root", "--restart", "--wps-namelist"])
def test_an_explicit_input_flag_is_left_as_given(tmp_path, flag):
    import argparse

    args = argparse.Namespace(prepared_root=None, restart=None, wps_namelist=None,
                              outdir=str(tmp_path), run_stamp="off")
    setattr(args, flag[2:].replace("-", "_"), str(tmp_path / "given"))
    assert go_cli._resume_prepare_only(args, tmp_path / "x.toml") is None

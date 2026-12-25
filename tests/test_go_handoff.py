"""`woof run` and `woof resume` take a configuration `woof domain` wrote for a forecast source.

3.0.19: `woof resume CONFIG --outdir RUN_DIR`, the line the help page gives for
continuing a forecast, refused every run `woof go` had started and named
another command, and `woof run CONFIG` refused the same file for a
[case_data] table the wizard never writes for its source.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

from woof import cli, go_cli, go_handoff

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "simulated_radar_bands.toml"


@pytest.fixture
def case(tmp_path, monkeypatch):
    config = tmp_path / "storm.toml"
    text = EXAMPLE.read_text(encoding="utf-8")
    if "[fetch]" not in text:
        text += '\n[fetch]\nsource = "hrrr"\ncycle = "2024-05-07T00"\nhours = 2\nout = "data"\n'
    config.write_text(text, encoding="utf-8")
    seen = {}

    def launched(args, *, observer=None):
        seen.update(vars(args))
        return 0

    monkeypatch.setattr(go_cli, "_go_launch", launched)
    monkeypatch.setattr("woof.capabilities.require_for_command", lambda command: None)
    monkeypatch.setattr("woof.bridges.check_startup_bridges", lambda *a, **k: None)
    monkeypatch.setattr("woof.resume._default_validate", lambda path: None)
    monkeypatch.setattr("woof.resume._default_read_header", lambda path: {})
    monkeypatch.setattr("woof.resume._check_set", lambda *a, **k: None)
    monkeypatch.chdir(tmp_path)
    return config, seen


def checkpoint(run: Path, leaf: str, hour: int, when: int) -> Path:
    folder = run / leaf
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"gpuwmrst_d01_2024-05-07_{hour:02d}_00_00.npz"
    path.write_bytes(b"checkpoint")
    os.utime(path, (when, when))
    return path


def test_the_example_is_a_go_configuration(case):
    assert go_handoff.is_go_config(case[0])


@pytest.mark.parametrize("leaf", ["chain/run", "run", "forecast/chain/run"])
@pytest.mark.parametrize("named", ["run folder", "case folder", "checkpoint folder", "nothing"])
def test_resume_continues_the_newest_checkpoint_of_a_go_run(case, leaf, named):
    config, seen = case
    folder = config.parent / "storm-go"
    checkpoint(folder / "run-20261212-170000Z_i202405070000Z", leaf, 5, 1000)
    run = folder / "run-20261213-170000Z_i202405070000Z"
    checkpoint(run, leaf, 1, 2000)
    newest = checkpoint(run, leaf, 2, 2100)
    given = {"run folder": ["--outdir", str(run)], "case folder": ["--outdir", str(folder)],
             "checkpoint folder": ["--outdir", str(run / leaf)], "nothing": []}[named]
    assert cli.main(["resume", str(config), *given, "--no-memory-gate"]) == 0
    assert Path(seen["restart"]).resolve() == newest.resolve()
    assert seen["command"] == "go" and seen["no_memory_gate"] is True
    # go writes the rest beside the run it continues, in its usual case folder.
    assert seen["outdir"] is None


def test_the_rest_of_a_run_draws_what_the_run_was_asked_for(case):
    """A run of ``--products refl`` that stopped drew every product once resumed."""
    import json

    config, seen = case
    run = config.parent / "storm-go" / "run-20261213-170000Z_i202405070000Z"
    checkpoint(run, "chain/run", 2, 2000)
    (run / "events.jsonl").write_text(json.dumps({"event": "resolved_plan", "run_options": {
        "render_products": "refl", "grib2": True}}) + "\n", encoding="utf-8")
    assert cli.main(["resume", str(config)]) == 0
    assert seen["render_products"] == "refl" and seen["grib2"] is True


def test_the_rest_of_a_run_under_another_folder_stays_there(case):
    config, seen = case
    elsewhere = config.parent / "big-disk" / "monday"
    run = elsewhere / "run-20261213-170000Z_i202405070000Z"
    named = checkpoint(run, "chain/run", 1, 2000)
    checkpoint(run, "chain/run", 2, 2100)
    assert cli.main(["resume", str(config), "--outdir", str(run), "--from", str(named)]) == 0
    assert Path(seen["restart"]).resolve() == named.resolve()
    assert Path(seen["outdir"]).resolve() == elsewhere.resolve()


def test_a_run_without_checkpoints_says_where_it_looked(case, capsys):
    config, seen = case
    (config.parent / "storm-go" / "run-20261213-170000Z_i202405070000Z" / "chain" / "run").mkdir(parents=True)
    assert cli.main(["resume", str(config)]) == 2
    said = capsys.readouterr().err
    assert "storm-go" in said and "restart_interval_s" in said and not seen


def test_run_hands_a_go_configuration_to_go_with_its_flags(case):
    config, seen = case
    assert cli.main(["run", str(config), "--products", "refc", "--no-memory-gate"]) == 0
    assert Path(seen["config"]) == config and seen["restart"] is None
    assert seen["render_products"] == "refc" and seen["no_memory_gate"] is True
    assert seen["outdir"] is None
    assert cli.main(["run", str(config), "--outdir", str(config.parent / "here")]) == 0
    assert Path(seen["outdir"]) == config.parent / "here"


def test_a_supervisor_flag_is_refused_by_name(case, capsys):
    config, seen = case
    assert cli.main(["run", str(config), "--prep-timeout", "60"]) == 2
    assert "--prep-timeout" in capsys.readouterr().err and not seen


def test_a_configuration_with_declared_inputs_keeps_its_own_route(case):
    config, _ = case
    config.write_text(config.read_text(encoding="utf-8") + '\n[case_data]\nforcing = ["x.grib"]\n',
                      encoding="utf-8")
    assert not go_handoff.is_go_config(config)


# ---------------------------------------------------------------------------
# The same forecast, run longer
# ---------------------------------------------------------------------------


def _finished(monkeypatch, hours: float, *, elapsed: float | None = None):
    monkeypatch.setattr(go_cli, "_checkpoint_header", lambda path: {
        "elapsed_seconds": (hours if elapsed is None else elapsed) * 3600.0,
        "config": {"run_seconds": hours * 3600.0}})


def _length(config: Path) -> float:
    import tomllib
    return tomllib.loads(config.read_text(encoding="utf-8"))["experiment"]["run_seconds"] / 3600.0


def test_a_finished_run_says_how_to_run_it_longer(case, monkeypatch, capsys):
    config, seen = case
    run = config.parent / "storm-go" / "run-20261213-170000Z_i202405070000Z"
    checkpoint(run, "chain/run", 2, 1000)
    _finished(monkeypatch, _length(config))
    assert cli.main(["resume", str(config)]) != 0
    said = capsys.readouterr().err
    assert "is finished" in said and "--hours N" in said and not seen


@pytest.mark.parametrize("named", ["config", "run folder"])
def test_hours_prepares_only_what_is_added_and_goes_on_from_the_checkpoint(case, monkeypatch, named):
    import json
    import tomllib

    config, _ = case
    length = _length(config)
    folder = config.parent / "storm-go"
    run = folder / "run-20261213-170000Z_i202405070000Z"
    newest = checkpoint(run, "chain/run", 2, 1000)
    downloads = folder / "downloads" / "key"
    downloads.mkdir(parents=True)
    (run / "events.jsonl").write_text(json.dumps({
        "event": "resolved_plan", "config_source": str(config),
        "run_options": {"data_dir": str(downloads), "render_products": "refl"}}) + "\n", encoding="utf-8")
    _finished(monkeypatch, length)
    launches = []

    def launched(args, *, observer=None):
        launches.append(dict(vars(args)))
        if args.prepare_only:
            made = Path(args.outdir) / "run-20261213-180000Z_i202405070000Z"
            (made / "prepared").mkdir(parents=True)
            bound = made / "experiment.toml"
            bound.write_text(Path(args.config).read_text(encoding="utf-8"), encoding="utf-8")
            go_cli._prepare_only_finished(args, config=Path(args.config), run_dir=made,
                                          prepared_root=made / "prepared", experiment_config=bound,
                                          wps_namelist=bound)
        return 0

    monkeypatch.setattr(go_cli, "_go_launch", launched)
    target = str(config) if named == "config" else str(run)
    hours = length + 4
    assert cli.main(["resume", target, "--hours", f"{hours:g}"]) == 0
    prepare, forecast = launches
    assert prepare["prepare_only"] and prepare["restart"] is None
    assert Path(prepare["data_dir"]) == downloads  # what was downloaded is not fetched again
    longer = tomllib.loads(Path(prepare["config"]).read_text(encoding="utf-8"))
    original = tomllib.loads(config.read_text(encoding="utf-8"))
    assert longer["experiment"]["run_seconds"] == hours * 3600.0 and longer["fetch"]["hours"] >= hours
    for table in (longer, original):
        table["experiment"].pop("run_seconds"), table["fetch"].pop("hours"), table["fetch"].pop("out", None)
    assert longer == original
    assert Path(forecast["restart"]).resolve() == newest.resolve()
    assert Path(forecast["prepared_root"]).name == "prepared" and forecast["wps_namelist"] is not None
    assert Path(forecast["outdir"]).resolve() == folder.resolve() and forecast["render_products"] == "refl"
    # Asked again after an interruption, the finished preparation is used as it is.
    launches.clear()
    assert cli.main(["resume", target, "--hours", f"{hours:g}"]) == 0
    assert [launch["prepare_only"] for launch in launches] == [False]


def test_an_hour_before_the_end_is_refused(case, monkeypatch, capsys):
    config, seen = case
    checkpoint(config.parent / "storm-go" / "run-20261213-170000Z_i202405070000Z", "chain/run", 2, 1000)
    _finished(monkeypatch, _length(config), elapsed=0.5)
    assert cli.main(["resume", str(config), "--hours", "0.25"]) != 0
    assert "before the end of this forecast" in capsys.readouterr().err and not seen

"""`woof branch` of a `woof go` run.

3.0.19 wrote the branch's folder, said it was ready, and then handed it to
`woof run`, which refused it for having no [case_data]; the folder stayed.
A go run reads a prepared bundle bound to its configuration by digest, so
its branch runs as `woof go --restart` does: same bundle, same bound
configuration, with the settings a restart may change taken from the copy.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

import woof.cli as cli
from woof import go_cli, stage_cli
from woof.branch import (BRANCHED_CONFIG_NAME, adopt_branch, prepare_branch)
from woof.experiment import load_experiment

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "simulated_radar_bands.toml"
START = "2024-05-07_00_00_00"


def _sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _settings(path) -> dict:
    from woof.experiment import experiment_config_document
    from woof.runplan import _jsonable

    return json.loads(json.dumps(experiment_config_document(load_experiment(path)),
                                 default=_jsonable))


def _checkpoint(path: Path, header: dict) -> None:
    arrays = {"state/u": np.arange(6, dtype=np.float32).reshape(2, 3)}
    header = {"format_version": 3, "grid_id": 1, "array_manifest": {
        name: {"shape": list(value.shape), "dtype": str(value.dtype)}
        for name, value in arrays.items()}, **header}
    with path.open("wb") as stream:
        np.savez(stream, __gpuwm_restart_header__=np.frombuffer(
            json.dumps(header).encode(), dtype=np.uint8), **arrays)


@pytest.fixture()
def go_run(tmp_path, monkeypatch):
    """What `woof go radar.toml --keep-checkpoints 0` leaves (HRRR route)."""

    case = tmp_path / "case"
    case.mkdir()
    config = case / "radar.toml"
    config.write_text(EXAMPLE.read_text(encoding="utf-8"), encoding="utf-8")
    folder = case / "radar-go" / "run-20261212-170000Z_i202405070000Z"
    bundle = folder / "chain" / "hrrr-root-prep"
    bundle.mkdir(parents=True)
    generated = bundle / "experiment.toml"
    generated.write_text("# published by the preparation\n"
                         + config.read_text(encoding="utf-8"), encoding="utf-8")
    wps = bundle / "namelist.wps"
    wps.write_text("&share\n/\n", encoding="utf-8")
    (bundle / "public-wrapper-result.json").write_text(json.dumps({
        "portable_bundle": {"experiment_config": str(generated),
                            "wps_namelist": str(wps)}}), encoding="utf-8")
    run = folder / "chain" / "run"
    run.mkdir(parents=True)
    events = [{"event": "resolved_plan", "config_source": str(config),
               "config_sha256": _sha(config), "run_options": {},
               "configuration": {"experiment": _settings(config)}},
              {"event": "stage_finished", "stage": "prepare",
               "prepared_root": str(bundle)}]
    (folder / "events.jsonl").write_text(
        "".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")
    stop = float(load_experiment(config).run_seconds)
    for hour, elapsed in (("00_30_00", stop / 4), ("01_00_00", stop / 2)):
        _checkpoint(run / f"gpuwmrst_d01_2024-05-07_{hour}.npz", {
            "elapsed_seconds": elapsed, "config": {"run_seconds": stop},
            "experiment_fingerprint_components": {"authority_sha256": {
                "experiment_config": _sha(generated), "wps_namelist": _sha(wps)}}})
    monkeypatch.setattr(stage_cli, "resolve_bundle", lambda root: {
        "document": bundle / "proof.json", "layout": "single", "source": "hrrr",
        "payload": {"forcing_hours": [0, 1, 2, int(stop // 3600) + 1]}})
    return {"config": config, "folder": folder, "bundle": bundle, "wps": wps,
            "generated": generated, "run": run, "stop": stop,
            "window": (int(stop // 3600) + 1) * 3600.0}


def test_a_branch_names_the_bundle_the_run_read(go_run, tmp_path):
    plan = prepare_branch(config=go_run["config"], from_run=go_run["folder"],
                          outdir=tmp_path / "wider",
                          settings=["domain.1.history_interval_s=1800"])
    assert plan.checkpoint == go_run["run"] / "gpuwmrst_d01_2024-05-07_01_00_00.npz"
    assert plan.prepared.prepared_root == go_run["bundle"]
    assert plan.prepared.wps_namelist == go_run["wps"]
    # The bundle's digests name the preparation's copy, not the user's file.
    assert plan.prepared.bound_config == go_run["generated"]
    assert load_experiment(plan.config_path).root.history_interval_s == 1800
    assert plan.receipt["parent"]["prepared"]["prepared_root"] == str(go_run["bundle"])


def test_the_launched_output_table_is_kept(go_run, tmp_path):
    """The HRRR preparation's published copy carries no [output] table."""

    generated = go_run["generated"]
    assert "[output]" not in generated.read_text(encoding="utf-8")
    config = go_run["config"]
    config.write_text(config.read_text(encoding="utf-8")
                      + '\n[output]\npreset = "minimal"\n', encoding="utf-8")
    events = go_run["folder"] / "events.jsonl"
    rows = [json.loads(line) for line in events.read_text().splitlines()]
    rows[0]["config_sha256"] = _sha(config)
    events.write_text("".join(json.dumps(row) + "\n" for row in rows))
    plan = prepare_branch(config=config, from_run=go_run["folder"],
                          outdir=tmp_path / "wider")
    assert load_experiment(plan.config_path).output.preset == "minimal"


def test_the_folder_go_was_given_finds_the_newest_launch(go_run, tmp_path):
    plan = prepare_branch(config=go_run["config"], from_run=go_run["folder"].parent,
                          outdir=tmp_path / "wider")
    assert plan.parent_run == go_run["run"]


@pytest.mark.parametrize("settings,said", [
    (lambda run: [f"run_seconds={run['window'] + 3600:g}"], "prepared boundaries end at"),
    (lambda run: [f"run_seconds={run['stop'] / 4:g}"], "nothing is left to forecast"),
])
def test_a_length_the_run_cannot_have_leaves_no_folder(go_run, tmp_path, settings, said):
    with pytest.raises(ValueError, match=said):
        prepare_branch(config=go_run["config"], from_run=go_run["folder"],
                       outdir=tmp_path / "wider", settings=settings(go_run))
    assert not (tmp_path / "wider").exists()


def test_a_run_without_a_record_is_refused_before_anything_is_written(tmp_path, go_run):
    (go_run["folder"] / "events.jsonl").unlink()
    with pytest.raises(ValueError, match="no woof go run folder"):
        prepare_branch(config=go_run["config"], from_run=go_run["folder"],
                       outdir=tmp_path / "wider")
    assert not (tmp_path / "wider").exists()


def test_the_branch_reaches_the_forecast_runner_with_both_configs(
        go_run, tmp_path, monkeypatch):
    seen = {}

    def execute(plan, *, events):
        seen["plan"] = plan
        return 0

    from woof import capabilities, runplan
    monkeypatch.setattr(capabilities, "require_for_command", lambda *a, **k: None)
    monkeypatch.setattr(go_cli, "_require_forecast_device", lambda *a, **k: None)
    monkeypatch.setattr(go_cli, "render_extra_missing", lambda *a, **k: None)
    monkeypatch.setattr(runplan, "execute_plan", execute)
    out = tmp_path / "wider"
    code = cli.main(["branch", str(go_run["config"]), "--from-run", str(go_run["folder"]),
                     "--outdir", str(out), "--set", "output.preset=minimal"])
    assert code == 0
    options = seen["plan"].run_options
    assert Path(seen["plan"].config_path) == out / BRANCHED_CONFIG_NAME
    assert options["bound_config"] == str(go_run["generated"])
    assert options["prepared_root"] == str(go_run["bundle"])
    assert options["restart"].endswith("gpuwmrst_d01_2024-05-07_01_00_00.npz")
    assert Path(seen["plan"].output_root) == out / "forecast"


def test_a_supervisor_flag_is_refused_before_anything_is_written(go_run, tmp_path, capsys):
    out = tmp_path / "wider"
    assert cli.main(["branch", str(go_run["config"]), "--from-run", str(go_run["folder"]),
                     "--outdir", str(out), "--no-supervise"]) == 2
    assert "--no-supervise" in capsys.readouterr().err
    assert not out.exists()


def test_the_sim_command_binds_the_bundle_and_hands_the_branch_beside_it(tmp_path):
    bundle = {"layout": "single", "source": "hrrr", "document": tmp_path / "proof.json",
              "head_sha256": "a" * 64}
    command = stage_cli.sim_command(
        bundle, experiment_config=tmp_path / "bound.toml",
        wps_namelist=tmp_path / "namelist.wps", outdir=tmp_path / "out",
        branch_config=tmp_path / "branch.toml")
    assert command[command.index("--experiment-config") + 1].endswith("bound.toml")
    assert command[command.index("--branch-config") + 1].endswith("branch.toml")


def test_the_runner_takes_only_what_a_restart_may_change(go_run, tmp_path):
    bound = go_run["generated"]
    text = bound.read_text(encoding="utf-8")
    exp = load_experiment(bound)
    plan = prepare_branch(config=go_run["config"], from_run=go_run["folder"],
                          outdir=tmp_path / "wider",
                          settings=["domain.1.history_interval_s=1800",
                                    f"run_seconds={go_run['window']:g}"])
    adopted = adopt_branch(exp, plan.config_path, bound_config=bound)
    assert adopted.run_seconds == go_run["window"]
    assert adopted.root.run.run_seconds == go_run["window"]
    assert adopted.root.history_interval_s == 1800
    assert adopted.root.run.output_interval_s == 1800
    other = tmp_path / "other.toml"
    import re
    changed = re.sub(r"(?m)^epssm = 0.5", lambda m: "epssm = 0.31", text)
    assert changed != text
    other.write_text(changed, encoding="utf-8")
    with pytest.raises(ValueError, match="is not a branch of"):
        adopt_branch(exp, other, bound_config=bound)


def test_a_resume_of_a_branch_keeps_its_settings(go_run, tmp_path, monkeypatch):
    """A branch's own checkpoint binds the branch's config and the bundle's."""

    plan = prepare_branch(config=go_run["config"], from_run=go_run["folder"],
                          outdir=tmp_path / "wider",
                          settings=["domain.1.history_interval_s=1800"])
    forecast = plan.outdir / "forecast"
    run = forecast / "chain" / "run"
    run.mkdir(parents=True)
    (forecast / "events.jsonl").write_text(json.dumps({
        "event": "resolved_plan", "config_source": str(plan.config_path),
        "config_sha256": _sha(plan.config_path),
        "run_options": {"prepared_root": str(go_run["bundle"]),
                        "wps_namelist": str(go_run["wps"]),
                        "bound_config": str(go_run["generated"])},
        "configuration": {"experiment": _settings(plan.config_path)}}) + "\n",
        encoding="utf-8")
    checkpoint = run / "gpuwmrst_d01_2024-05-07_01_00_00.npz"
    checkpoint.write_bytes((go_run["run"] / checkpoint.name).read_bytes())
    seen = {}
    monkeypatch.setattr(go_cli, "_registered_launch",
                        lambda args, **kwargs: seen.update(kwargs, bound=args.bound_config) or 0)
    args = cli.build_parser().parse_args(
        ["go", str(plan.config_path), "--restart", str(checkpoint)])
    assert go_cli._go_launch(args) == 0
    assert Path(seen["plan_config"]) == plan.config_path
    assert Path(seen["bound"]) == go_run["generated"]


def _args(go_run):
    from types import SimpleNamespace

    return SimpleNamespace(
        restart=go_run["run"] / "gpuwmrst_d01_2024-05-07_01_00_00.npz",
        prepared_root=None, wps_namelist=None)


def test_go_restarts_the_run_at_a_shorter_step(go_run):
    """The rescue: edit the step in the configuration and restart it."""

    config = go_run["config"]
    text = config.read_text(encoding="utf-8")
    old = next(line for line in text.splitlines() if line.startswith("time_step ="))
    config.write_text(text.replace(old, "time_step = 5"), encoding="utf-8")
    args = _args(go_run)
    assert go_cli._checkpoint_go_run_bindings(args, config) == config
    assert args.bound_config == go_run["generated"]
    bound = load_experiment(go_run["generated"])
    run = adopt_branch(bound, config, bound_config=go_run["generated"])
    assert run.root.run.dt == 5.0 != bound.root.run.dt

    config.write_text(text.replace(old, "time_step = 5").replace("epssm = 0.5", "epssm = 0.31"),
                      encoding="utf-8")
    with pytest.raises(go_cli.GoRefusal, match="epssm"):
        go_cli._checkpoint_go_run_bindings(_args(go_run), config)


def test_a_file_edited_in_place_is_matched_to_the_runs_own_copy(go_run):
    """Breakage: a run whose bundle is bound to the launched file itself (every
    route but HRRR's) had no copy of it once the user edited the step."""

    config, folder = go_run["config"], go_run["folder"]
    text = config.read_text(encoding="utf-8")
    go_run["generated"].unlink()
    (go_run["bundle"] / "public-wrapper-result.json").write_text(json.dumps({
        "portable_bundle": {"experiment_config": str(config), "wps_namelist": str(go_run["wps"])}}),
        encoding="utf-8")
    for path in go_run["run"].glob("gpuwmrst*.npz"):
        _checkpoint(path, {
            "elapsed_seconds": go_run["stop"] / 2, "config": {"run_seconds": go_run["stop"]},
            "experiment_fingerprint_components": {"authority_sha256": {
                "experiment_config": _sha(config), "wps_namelist": _sha(go_run["wps"])}}})
    old = next(line for line in text.splitlines() if line.startswith("time_step ="))
    config.write_text(text.replace(old, "time_step = 5"), encoding="utf-8")
    with pytest.raises(go_cli.GoRefusal, match="kept no copy.*woof branch"):
        go_cli._checkpoint_go_run_bindings(_args(go_run), config)
    kept = folder / "run-config.toml"
    kept.write_text(text, encoding="utf-8")
    args = _args(go_run)
    assert go_cli._checkpoint_go_run_bindings(args, config) == config
    assert args.bound_config == kept


#: One edit for each kind of setting docs/public/RESTARTS.md lists as free,
#: and where the forecast must then read it.
_FREE = {
    "history interval": (("history_interval_s = 3600.0", "history_interval_s = 900.0"),
                         lambda run: (run.root.history_interval_s, run.root.run.output_interval_s), (900.0, 900.0)),
    "more output fields": (("[[domain]]\n", '[[domain]]\noutput = { preset = "severe" }\n'),
                           lambda run: run.root.output.preset, "severe"),
    "checkpoint interval": (("restart_interval_s = 3600.0", "restart_interval_s = 1800.0"),
                            lambda run: run.restart_interval_s, 1800.0),
    "diagnostics": (("[shared]\n", "[shared]\nnwp_diagnostics = 1\nuh_layers = 1\n"),
                    lambda run: (run.root.run.nwp_diagnostics, run.root.run.uh_layers), (1, 1)),
}


@pytest.mark.parametrize("kind", sorted(_FREE))
def test_go_goes_on_from_a_checkpoint_with_every_change_the_guide_allows(go_run, kind):
    """Breakage: a new output interval or more output fields were refused, and the refusal said to start over."""

    (old, new), read, wanted = _FREE[kind]
    config = go_run["config"]
    text = config.read_text(encoding="utf-8")
    drop = [line.split(" =")[0] for line in new.splitlines() if " = " in line and line not in old]
    kept = "\n".join(line for line in text.splitlines()
                     if old.startswith("[") is False or line.split(" =")[0] not in drop) + "\n"
    if not old.startswith("["):
        name = old.split(" =")[0]
        kept = "\n".join(new if line.startswith(name + " =") else line for line in text.splitlines()) + "\n"
    else:
        kept = kept.replace(old, new, 1)
    config.write_text(kept, encoding="utf-8")
    assert kept != text and new.strip() in kept
    args = _args(go_run)
    assert go_cli._checkpoint_go_run_bindings(args, config) == config
    assert args.bound_config == go_run["generated"]
    run = adopt_branch(load_experiment(go_run["generated"]), config, bound_config=go_run["generated"])
    assert read(run) == wanted


def test_a_restart_takes_the_adaptive_clocks_new_limits(go_run):
    """Breakage: a changed CFL target passed the check and was then left out of the run."""

    config, bound = go_run["config"], go_run["generated"]
    for path in (config, bound):
        text = path.read_text(encoding="utf-8")
        text = "\n".join(line for line in text.splitlines() if not line.startswith("use_adaptive_time_step")) + "\n"
        path.write_text(text.replace("[shared]\n", "[shared]\nuse_adaptive_time_step = true\ntarget_cfl = 1.2\n", 1),
                        encoding="utf-8")
    config.write_text(config.read_text(encoding="utf-8").replace("target_cfl = 1.2", "target_cfl = 0.8"), encoding="utf-8")
    run = adopt_branch(load_experiment(bound), config, bound_config=bound)
    assert run.root.run.target_cfl == 0.8


def test_a_nested_run_goes_on_under_the_configuration_its_forecast_read(go_run):
    """A storm-nest run resumed under the bundle's published copy, which has no
    spawn, follow or retire tables, and its restore refused the nests' caches
    (four-card machine, 21 Dec 2026). A tree's forecast reads the user's file."""

    from woof.prepared_domain_tree_forecast import REPORT_SCHEMA

    for path in go_run["run"].glob("gpuwmrst*.npz"):
        _checkpoint(path, {
            "elapsed_seconds": go_run["stop"] / 2, "config": {"run_seconds": go_run["stop"]},
            "experiment_fingerprint_components": {"schema": REPORT_SCHEMA}})
    args = _args(go_run)
    assert go_cli._checkpoint_go_run_bindings(args, go_run["config"]) == go_run["config"]
    assert args.prepared_root == go_run["bundle"].resolve() and args.wps_namelist == go_run["wps"]
    assert getattr(args, "bound_config", None) is None

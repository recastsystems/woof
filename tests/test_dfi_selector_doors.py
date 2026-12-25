"""dfi_opt 2 (DDFI) and 3 (TDFI) are accepted where a run is configured.

3.0.16 refused both by name: their backward pass went to not-a-number on real
3 km starts, because the advection's upwind dissipation lacked WRF's sign of
the time step (fixed; tests/test_dfi_backward_advection.py).  Every
configuration door loads through config.validate_run_config, and the WRF
namelist importer reads &dfi_control; both now carry 2 and 3.  What stays
refused, by name: moist_adv_dfi_opt 2 with a backward filter, the monotonic
transport, which this port runs forward in time only (moist_adv_opt = 2
since 3.0.20).  1, the
positive-definite transport, carries the sign since 3.0.19.  The
commands are driven as a user types them, past a stand-in for the card check,
with --dry-run.  No card, no network, no source data.
"""

from __future__ import annotations

import copy
import re

import pytest

from woof import dfi_control

NAMES = {2: "DDFI", 3: "TDFI"}
WINDOW = {1: "dfi_fwdstop_seconds = 600\n",
          2: "dfi_bckstop_seconds = -600\ndfi_fwdstop_seconds = 600\n",
          3: "dfi_bckstop_seconds = -1200\ndfi_fwdstop_seconds = 600\n"}


def _says_the_vapour_transport_is_refused(text, selector, moist):
    text = " ".join(str(text).split())
    assert (f"moist_adv_dfi_opt = {moist} with dfi_opt = {selector} ({NAMES[selector]}) "
            "is not supported") in text
    assert "which this port runs forward in time only" in text
    assert "Set moist_adv_dfi_opt = 0" in text


def _config(tmp_path, selector, moist=None):
    from woof import cyclone_setup

    text, _exp = cyclone_setup.configuration_text(
        cycle="2026091112", point=(16.38581807563628, -123.76623740203063), hours=6)
    extra = f"dfi_opt = {selector}\n" + WINDOW[selector]
    if moist is not None:
        extra += f"moist_adv_dfi_opt = {moist}\n"
    # The emitter may quote the table's name.
    text, found = re.subn(r'(?m)^\["?shared"?\]$', lambda header: f"{header[0]}\n" + extra, text)
    assert found == 1
    path = tmp_path / "case.toml"
    path.write_text(text, encoding="utf-8")
    return path


@pytest.mark.parametrize("selector", [1, 2, 3])
def test_the_configuration_door_accepts_every_wrf_filter(tmp_path, selector):
    from woof.experiment import load_experiment

    run = load_experiment(_config(tmp_path, selector)).root.run
    assert (run.dfi_opt, run.moist_adv_dfi_opt) == (selector, 0)


@pytest.mark.parametrize("selector", [2, 3])
def test_a_backward_filter_refuses_the_monotonic_vapour_transport(tmp_path, selector):
    from woof.experiment import load_experiment

    with pytest.raises(ValueError) as refused:
        load_experiment(_config(tmp_path, selector, 2))
    _says_the_vapour_transport_is_refused(refused.value, selector, 2)


@pytest.mark.parametrize("selector", [2, 3])
def test_a_backward_filter_takes_the_positive_definite_vapour_transport(tmp_path, selector):
    """moist_adv_dfi_opt = 1: pd_advection's backward tier carries WRF's sign of the time step."""
    from woof.experiment import load_experiment

    run = load_experiment(_config(tmp_path, selector, 1)).root.run
    assert (run.dfi_opt, run.moist_adv_dfi_opt) == (selector, 1)


@pytest.mark.parametrize("moist", [1, 2])
def test_the_forward_filter_keeps_its_vapour_transport(tmp_path, moist):
    """DFL integrates forward only: moist_adv_dfi_opt stays open to it."""
    from woof.experiment import load_experiment

    assert load_experiment(_config(tmp_path, 1, moist)).root.run.moist_adv_dfi_opt == moist


def _command(tmp_path, monkeypatch, capsys, command, selector):
    from woof import cli, forecast_gpu

    monkeypatch.setattr(forecast_gpu, "forecast_gpu_gap", lambda *a, **k: None)
    monkeypatch.setenv("WOOF_FETCH_STORE", "off")
    case = tmp_path / str(selector)
    case.mkdir()
    monkeypatch.chdir(case)
    config, out, data = _config(case, selector), case / "out", case / "data"
    argv = [command[0], str(config), *command[1:]]
    if command[0] != "check":
        argv += ["--outdir", str(out), "--data-dir", str(data)]
    try:
        code = cli.main(argv)
    except SystemExit as stop:
        code = stop.code
    said = capsys.readouterr()
    return code, " ".join((said.out + said.err).split())


@pytest.mark.parametrize("selector", [2, 3])
@pytest.mark.parametrize("command", [["go", "--dry-run"], ["check"]], ids=lambda c: " ".join(c))
def test_each_command_accepts_a_backward_filter(tmp_path, monkeypatch, capsys, command, selector):
    """The command does with 2 and 3 what it does with the forward filter."""
    code, text = _command(tmp_path, monkeypatch, capsys, command, selector)
    control, _ = _command(tmp_path, monkeypatch, capsys, command, 1)
    assert "is not supported" not in text, text
    assert "dfi_opt must be" not in text, text
    assert code == control, text


@pytest.mark.parametrize("selector", [2, 3])
@pytest.mark.parametrize("command", [["go", "--dry-run"], ["run"], ["check"]], ids=lambda c: " ".join(c))
def test_each_command_refuses_the_vapour_transports_before_it_fetches_or_writes(
        tmp_path, monkeypatch, capsys, command, selector):
    from woof import capabilities, cli, forecast_gpu

    monkeypatch.setattr(forecast_gpu, "forecast_gpu_gap", lambda *a, **k: None)
    # `run` asks for CuPy at its front door (capabilities.COMMAND_REQUIREMENTS) before it reads the namelist, so on an
    # install without CuPy (the public CPU job) that door answered instead of this one.
    monkeypatch.setattr(capabilities, "require_for_command", lambda command: None)
    monkeypatch.setenv("WOOF_FETCH_STORE", "off")
    monkeypatch.chdir(tmp_path)
    config, out, data = _config(tmp_path, selector, 2), tmp_path / "out", tmp_path / "data"
    argv = [command[0], str(config), *command[1:]]
    if command[0] != "check":
        argv += ["--outdir", str(out)]
    if command[0] == "go":
        argv += ["--data-dir", str(data)]
    try:
        code = cli.main(argv)
    except SystemExit as stop:
        code = stop.code
    said = capsys.readouterr()
    assert code not in (0, None), said.out + said.err
    _says_the_vapour_transport_is_refused(said.out + said.err, selector, 2)
    assert not out.exists() and not data.exists()


@pytest.mark.parametrize("selector", [2, 3])
def test_the_hrrr_route_configuration_accepts_a_backward_filter(selector):
    from woof.experiment import build_experiment
    from test_hrrr_configured_physics import _native_tables

    raw, _target = _native_tables()
    raw["shared"].update(dfi_opt=selector, dfi_bckstop_seconds=-600, dfi_fwdstop_seconds=600)
    assert build_experiment(copy.deepcopy(raw), source="HRRR route control").root.run.dfi_opt == selector
    raw["shared"].update(moist_adv_dfi_opt=1)
    assert build_experiment(copy.deepcopy(raw), source="HRRR route control").root.run.moist_adv_dfi_opt == 1
    raw["shared"].update(moist_adv_dfi_opt=2)
    with pytest.raises(ValueError) as refused:
        build_experiment(copy.deepcopy(raw), source="HRRR route control")
    _says_the_vapour_transport_is_refused(refused.value, selector, 2)


WINDOW_NAMELIST = ("dfi_bckstop_year=1999, dfi_bckstop_month=5, dfi_bckstop_day=3, "
                   "dfi_bckstop_hour=11, dfi_bckstop_minute=58,\n dfi_fwdstop_year=1999, "
                   "dfi_fwdstop_month=5, dfi_fwdstop_day=3, dfi_fwdstop_hour=12, dfi_fwdstop_minute=2,")


@pytest.mark.parametrize("selector", [2, 3])
def test_the_namelist_door_carries_a_backward_filter(tmp_path, selector):
    """What woof run --met-em, --wrfinput and import-namelist read."""
    import tomllib
    from test_namelist_door_rule import INPUT_TEXT, _import

    text, _report = _import(tmp_path, INPUT_TEXT + f"&dfi_control\n dfi_opt = {selector},\n {WINDOW_NAMELIST}\n/\n")
    shared = tomllib.loads(text)["shared"]
    assert (shared["dfi_opt"], shared["dfi_bckstop_seconds"], shared["dfi_fwdstop_seconds"]) == (selector, -120, 120)


@pytest.mark.parametrize("selector", [2, 3])
def test_the_namelist_door_refuses_the_vapour_transports_and_names_the_line(tmp_path, selector):
    from woof.namelist_import import NamelistRefusal
    from test_namelist_door_rule import INPUT_TEXT, _import

    text = INPUT_TEXT + f"&dfi_control\n dfi_opt = {selector},\n {WINDOW_NAMELIST}\n/\n"
    text, found = re.subn(r"(?mi)^&dynamics\s*$", "&dynamics\n moist_adv_dfi_opt = 2,", text, count=1)
    assert found == 1
    with pytest.raises(NamelistRefusal) as refused:
        _import(tmp_path, text)
    assert "&dynamics moist_adv_dfi_opt" in str(refused.value)
    _says_the_vapour_transport_is_refused(refused.value, selector, 2)


def test_a_namelist_restart_does_not_ask_for_the_filter_again():
    assert dfi_control.import_dfi({"dfi_control": {"dfi_opt": [3]},
                                   "time_control": {"restart": [True]}}, error=None) == {}


def test_the_registry_lists_wrfs_four_and_keeps_preparations_usable():
    """The row's warnings are in no preparation's identity; its list is.

    Shortening the list moved the physics identity: every preparation 3.0.15
    made, filter or not, would have been refused as changed.
    """
    from woof import physics_registry as registry

    document = copy.deepcopy(dict(registry.physics_registry()))
    row = document["parameters"]["dfi_opt"]
    assert row["enum"] == [0, 1, 2, 3]
    assert "moist_adv_dfi_opt must be 0 or 1, and its 2 is refused by name" in row["warnings"][0]
    assert "refused by name before the run starts" not in row["warnings"][0]
    now = registry.registry_physics_parts(document)
    del row["warnings"]
    assert registry.registry_physics_parts(document) == now
    row["enum"] = [0, 1]
    moved = registry.registry_physics_parts(document)
    assert [part for part in now if now[part] != moved[part]] == ["parameters.dfi_opt"]

"""A forecast configuration's own [hydro] table: accepted and validated by the experiment loader, and read by the
hydro door as the same explicit request as ``--hydro on`` (docs/public/HYDRO.md, "Settings and runtime composition").

Breakage these prevent: ``woof go`` and ``woof check`` stopped on a [hydro] table with "does not have a table
'hydro'", so hydrology could be turned on only by ``--hydro on`` or a separate settings file, and a runner started
without ``go`` could not be asked for it at all.
"""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from woof.ensemble.optional_routing import activation_receipt
from woof.experiment import load_experiment
from woof.hydro import door, runtime

ROOT = Path(__file__).resolve().parents[1]
CONUS = ROOT / "configs" / "conus3km.toml"


def _config(tmp_path, hydro_text, name="forecast.toml"):
    """The shipped CONUS experiment with ``hydro_text`` after its tables (a top-level key goes before them)."""
    path = tmp_path / name
    if hydro_text.startswith("[") or not hydro_text:
        path.write_text(CONUS.read_text() + "\n" + hydro_text)
    else:
        path.write_text(hydro_text + "\n" + CONUS.read_text())
    return path


def _box_geometry():
    points = [(30.0 + j / 4, -98.0 + i / 4) for j in range(5) for i in range(5)]
    return door.geometry_from_points([p[0] for p in points], [p[1] for p in points], center_lon=-97.5,
                                     parent_lsm=4, grid_key="k" * 64)


def _prepared_providers(tmp_path):
    """One prepared provider row covering the test box (no native tools, no build)."""
    manifest = tmp_path / "prepared" / "manifest.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps({"schema": "arwen.nextgen.hydrofabric.v1"}))
    shipped = json.loads(door.TABLE.read_text())
    shipped["providers"] = [{
        "id": "test-prepared", "owner": "test", "priority": 1, "kind": "prepared",
        "coverage": [[-99.0, 29.0, -96.0, 32.0]], "min_covered_fraction": 0.0,
        "realization": "lower-colorado-hyfeatures", "manifest_binding": "fabric_manifest",
        "manifest": str(manifest),
        "data_licence": {"status": "verified", "name": "test terms", "reason": "test row", "attribution": "test"}}]
    path = tmp_path / "providers.json"
    path.write_text(json.dumps(shipped))
    return path, manifest


@pytest.fixture
def clean_hydro_env(monkeypatch, tmp_path):
    for name in (door.ENV_DECISION, runtime.ENV_SETTINGS, runtime.ENV_ENABLED, door.ENV_TABLE, door.ENV_CACHE):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GPUWM_CASE_DATA_ROOT", str(tmp_path / "case-data"))
    yield monkeypatch
    for name in (door.ENV_DECISION, runtime.ENV_SETTINGS, runtime.ENV_ENABLED):
        os.environ.pop(name, None)


# -- the loader: woof go, woof check and the runner all load through it ------

def test_a_hydro_table_loads_with_the_forecast(tmp_path):
    experiment = load_experiment(_config(tmp_path, "[hydro]\nenabled = true\n"))
    assert len(experiment.domains) == 1


def test_a_hydro_table_with_runtime_settings_loads(tmp_path):
    text = ('[hydro]\nenabled = true\nrealization = "parent-noahmp-routed"\nnumerics = "fast"\n'
            'interval_seconds = 300\n\n[hydro.settings_bindings]\nfabric_manifest = "/prepared/manifest.json"\n')
    load_experiment(_config(tmp_path, text))


@pytest.mark.parametrize("text,words", [
    ("[hydro]\nenable = true\n", "has no key 'enable' (did you mean 'enabled'?)"),
    ('[hydro]\nenabled = "yes"\n', "[hydro] enabled"),
    ('[hydro]\nenabled = true\nnumerics = "strcit"\n', '"fast" or "strict"'),
    ('[hydro]\nenabled = true\nrealization = "no-such-row"\n', "unknown realization 'no-such-row'"),
    ("[hydro]\nenabled = true\ninterval_seconds = -300\n", "positive number of seconds"),
    ('[hydro]\nenabled = true\ndriver_factory = "os:system"\n', "woof module:callable"),
    ('[hydro]\nenabled = true\ncase_directory = "/x"\n', "has no key 'case_directory'"),
    ("hydro = true\n", "must be a TOML table"),
])
def test_a_misspelled_hydro_key_or_value_refuses_by_name(tmp_path, text, words):
    with pytest.raises(ValueError) as error:
        load_experiment(_config(tmp_path, text))
    assert words in str(error.value)
    assert "does not have a table" not in str(error.value)


def test_every_shipped_realization_row_key_is_a_table_key():
    """A row's own settings key may be overridden from the table (woof.hydro.config.configure)."""
    from woof.hydro.config import _TABLE
    keys = runtime.forecast_table_keys()
    for row in json.loads(_TABLE.read_text())["realizations"]:
        assert set(row.get("settings", {})) <= set(keys)


# -- the door: the table is the same request as --hydro on -----------------------

def test_enabled_table_couples_as_the_flag_does(tmp_path, clean_hydro_env):
    providers, manifest = _prepared_providers(tmp_path)
    clean_hydro_env.setenv(door.ENV_TABLE, str(providers))
    clean_hydro_env.setattr(door, "domain_geometry", lambda path: _box_geometry())
    table_config = _config(tmp_path, "[hydro]\nenabled = true\n", "table.toml")
    plain_config = _config(tmp_path, "", "plain.toml")

    by_table = runtime._launch_settings(None, str(table_config))
    by_flag = runtime._launch_settings("", str(plain_config))
    for settings, _, decision in (by_table, by_flag):
        assert settings["enabled"] is True
        assert settings["realization"] == "lower-colorado-hyfeatures"
        assert settings["settings_bindings"] == {"fabric_manifest": str(manifest)}
        assert decision["enabled"] is True and decision["reason"] == "fabric_covered"
        assert decision["provider"] == "test-prepared"
    assert by_table[2]["requested"] is None and by_flag[2]["requested"] == ""


def test_enabled_table_without_a_covering_fabric_refuses_as_the_flag_does(tmp_path, clean_hydro_env):
    clean_hydro_env.setattr(door, "domain_geometry", lambda path: _box_geometry())
    clean_hydro_env.setattr(door, "probe", lambda row: ["builder executable rw_hydro_world not found"])
    config = _config(tmp_path, "[hydro]\nenabled = true\n")
    with pytest.raises(door.HydroDoorRefusal) as error:
        door.resolve_launch(runtime.read_settings(config), requested=None, config_path=config)
    assert f"[hydro] enabled = true in {config.resolve()} asks for hydro but no hydrofabric covers" in str(error.value)
    with pytest.raises(door.HydroDoorRefusal, match="--hydro was requested but no hydrofabric covers"):
        door.resolve_launch({"enabled": True, "activation_reason": "cli_enabled"}, requested="",
                            config_path=config)


def test_a_table_turned_off_and_a_plain_run_still_run_without_hydro(tmp_path, clean_hydro_env):
    clean_hydro_env.setattr(door, "domain_geometry", lambda path: pytest.fail("no geometry read"))
    for text, reason in (("[hydro]\nenabled = false\n", "configuration_off"), ("", "default_off")):
        config = _config(tmp_path, text)
        settings, path, decision = door.resolve_launch(runtime.read_settings(config), requested=None,
                                                       config_path=config)
        assert settings["enabled"] is False and decision["reason"] == reason and path is None


def test_the_flag_overrides_a_table_that_turns_hydro_off(tmp_path, clean_hydro_env):
    config = _config(tmp_path, "[hydro]\nenabled = false\n")
    settings, _, decision = runtime._launch_settings("off", str(config))
    assert settings["enabled"] is False and decision["reason"] == "cli_off"
    clean_hydro_env.setattr(door, "domain_geometry", lambda path: _box_geometry())
    clean_hydro_env.setattr(door, "probe", lambda row: ["builder executable rw_hydro_world not found"])
    with pytest.raises(door.HydroDoorRefusal, match="--hydro was requested"):
        runtime._launch_settings("", str(config))


def test_a_runner_started_without_go_reads_the_table(tmp_path, clean_hydro_env):
    providers, manifest = _prepared_providers(tmp_path)
    clean_hydro_env.setenv(door.ENV_TABLE, str(providers))
    clean_hydro_env.setattr(door, "domain_geometry", lambda path: _box_geometry())
    config = _config(tmp_path, "[hydro]\nenabled = true\n")
    load_experiment(config)  # the runner loads its experiment through the same loader

    @runtime.forecast_scope
    def forecast(inputs):
        return activation_receipt(runtime.current_settings())
    receipt = forecast(SimpleNamespace(experiment_config=config))
    assert receipt["enabled"] is True
    assert receipt["door"]["reason"] == "fabric_covered" and receipt["door"]["provider"] == "test-prepared"
    assert door.ENV_DECISION not in os.environ

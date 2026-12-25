"""`woof fetch-tables CONFIG.toml` stages what that forecast reads, and `woof domain` names those files.

The breakage (item 25 of 20 Dec 2026): the README sent a user to `woof fetch-tables --wif` before
the first run; that staged the classic Thompson set (315 MiB), which the default 1 to 4 km suite (the
HRRR fork's Thompson, `thompson_version = "wrf_39_noaa"`) never reads, and `woof domain` told him the
run needed `qr_acr_qg_V4.dat` and `freezeH2O.dat`.  The run then made or fetched the fork set anyway.
"""
from __future__ import annotations

import argparse
import types

import pytest

from woof import table_assets
from woof.core import preflight
from woof.core.thompson_contract import CLASSIC_TABLE_ASSETS, FORK_TABLE_ASSETS


def _domain(mp, version):
    return types.SimpleNamespace(run=types.SimpleNamespace(mp_physics=mp, thompson_version=version))


@pytest.fixture
def empty_roots(tmp_path, monkeypatch):
    classic = tmp_path / "classic"
    fork = tmp_path / "fork"
    classic.mkdir()
    fork.mkdir()
    monkeypatch.setenv("WOOF_THOMPSON_TABLE_ROOT", str(classic))
    monkeypatch.setenv("WOOF_THOMPSON_FORK_TABLE_ROOT", str(fork))
    return classic, fork


def test_domain_names_the_fork_files_for_the_default_3km_suite(empty_roots, capsys):
    exp = types.SimpleNamespace(domains=(_domain(28, "wrf_39_noaa"),))
    preflight._warn_unstaged_physics_tables(exp, "forecast.toml")
    said = capsys.readouterr().err
    classic_only = {a.filename for a in CLASSIC_TABLE_ASSETS} - {a.filename for a in FORK_TABLE_ASSETS}
    assert not [name for name in classic_only if name in said], said
    assert all(a.filename in said for a in FORK_TABLE_ASSETS), said
    assert "woof fetch-tables forecast.toml" in said
    assert "warning" not in said


def test_a_classic_mp8_domain_still_hears_about_the_classic_set(empty_roots, capsys):
    exp = types.SimpleNamespace(domains=(_domain(8, "wrf_461"),))
    preflight._warn_unstaged_physics_tables(exp)
    said = capsys.readouterr().err
    assert "qr_acr_qg_V4.dat" in said
    assert "wrf_39_noaa" not in said


def test_fetch_tables_with_a_config_stages_that_forecast_and_not_the_classic_set(monkeypatch):
    calls = []
    monkeypatch.setattr(table_assets, "stage_tables_for_config",
                        lambda config, source_dir=None: calls.append(("config", config, source_dir)) or 0)
    monkeypatch.setattr(table_assets, "stage_classic_tables",
                        lambda args: calls.append(("classic",)) or 0)
    code = table_assets.fetch_tables_main(argparse.Namespace(from_dir=None, config="forecast.toml"))
    assert code == 0
    assert calls == [("config", "forecast.toml", None)]
    # Negative control: without a config the classic leg runs as before.
    calls.clear()
    assert table_assets.fetch_tables_main(argparse.Namespace(from_dir=None)) == 0
    assert calls == [("classic",)]


def test_the_config_leg_asks_the_run_s_own_list(monkeypatch, tmp_path, capsys):
    """The families and the aerosol domains come from the same functions the run door calls."""
    from woof import preparation_assets, tables

    fork_file = tables.TableFile("thompson-fork", tmp_path / "freezeH2O.dat", 5, "0" * 64)
    exp = types.SimpleNamespace(domains=(_domain(28, "wrf_39_noaa"),))
    monkeypatch.setattr(preflight, "_load_experiment_any", lambda path: exp)
    monkeypatch.setattr(preflight, "_run_acquired_wif_domains", lambda e, config: (1,))
    monkeypatch.setattr(tables, "not_yet_here", lambda e: (fork_file,))
    staged = []
    monkeypatch.setattr(preparation_assets, "stage_tables_for_run",
                        lambda e, say=print: staged.append(("tables", e)) or None)
    monkeypatch.setattr(preparation_assets, "stage_wif_for_run",
                        lambda domains, say=print: staged.append(("wif", domains)) or None)
    assert table_assets.stage_tables_for_config(tmp_path / "f.toml") == 0
    assert staged == [("tables", exp), ("wif", (1,))]
    assert "everything this forecast reads is staged" in capsys.readouterr().out


def test_the_parser_takes_the_config_as_an_optional_positional():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers()
    table_assets.register_cli(sub)
    assert parser.parse_args(["fetch-tables", "forecast.toml"]).config == "forecast.toml"
    assert parser.parse_args(["fetch-tables", "--wif"]).config is None

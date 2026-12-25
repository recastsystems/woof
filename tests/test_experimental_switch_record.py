"""A run with experimental switches on says so, and a strict run refuses them at its door.

THE BREAKAGE THIS PREVENTS
--------------------------
* Two histories that differ with nothing to say why: a run with the fast switches on wrote
  nothing about them in its console, ``report.json`` or history attributes.
* ``woof go`` under strict numerics with a fast switch on fetched and prepared the run, then
  failed in the forecast stage with a traceback and left a partial run folder.
* ``WOOF_THOMPSON_FAST_POW=1`` on a suite that does not read it (the default 3 km suite,
  ``mp_physics = 28``) was ignored without a word, in fast and in strict numerics, although
  docs/regional-fast.md says strict numerics refuses each switch by name.
* A default run (3.0.13: five fast parts on by default) whose history does not say which fast
  parts it ran with; and a restored run (``WOOF_FAST_DEFAULTS=0``) or a strict run whose history
  gains an attribute 3.0.12's did not have.
"""
from __future__ import annotations

import json
import types

import netCDF4
import numpy as np
import pytest

import woof.wrf_exact as exact
from woof import fp32
from woof.core import regional_speed as rs
from woof.core import thompson_fast_pow as fast_pow


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    from woof import numerics
    monkeypatch.setattr(numerics, "_mode", None)
    for name in (*rs.RECORDED_ENVS, rs.FAST_DEFAULTS_ENV, "GPUWM_WRF_EXACT", "GPUWM_NUMERICS"):
        monkeypatch.delenv(name, raising=False)
    # Inside one of ArWen's own doors (regional_speed.arwen_door_scope), where the defaults apply.
    monkeypatch.setenv(rs.FAST_DEFAULTS_ENV, "1")
    monkeypatch.setattr(exact, "ENABLED", False)
    # An adjoint test earlier in the same worker leaves its derivative seams attached, and a process that holds them
    # keeps the double-precision sources: this file asks what a plain forecast records.
    monkeypatch.setattr(fp32, "_HELD", [])
    monkeypatch.setattr(rs, "_adjoint_attached", lambda: False)
    monkeypatch.setattr(rs, "_NOT_READ", {})
    monkeypatch.setattr(rs, "_DEFAULT_NOT_READ", {})
    monkeypatch.setattr(rs, "_DEFAULT_TAKEN", set())
    monkeypatch.setattr(rs, "_ANNOUNCED", set())


FIVE = " ".join(rs.FAST_DEFAULT_ENVS)


def test_a_default_run_records_its_fast_defaults_and_no_switch(monkeypatch):
    assert rs.switches_set() == {} and rs.record() == {}
    fields = rs.report_fields()
    assert set(fields) == {"fast_numerics_defaults"}
    own = fields["fast_numerics_defaults"]
    assert (own["on"], own["taken"]) == (list(rs.FAST_DEFAULT_ENVS), [])
    assert own["binary32"]["binary32_kernels"] is True      # the arithmetic is on the record even before a kernel is built
    assert rs.wrfout_global_attrs() == {rs.FAST_DEFAULTS_ATTR: FIVE}
    # A switch set to 0 alone is a default run without that part.
    monkeypatch.setenv("GPUWM_RRTMG_FAST", "0")
    assert rs.record() == {}
    assert rs.wrfout_global_attrs() == {rs.FAST_DEFAULTS_ATTR: FIVE.replace("GPUWM_RRTMG_FAST ", "")}


@pytest.mark.parametrize("how", [("WOOF_FAST_DEFAULTS", "0"), ("GPUWM_WRF_EXACT", "1"),
                                 ("GPUWM_NUMERICS", "strict")])
def test_a_restored_or_strict_run_records_nothing(monkeypatch, how):
    monkeypatch.setenv(*how)
    assert rs.switches_set() == {}
    assert rs.record() == {} and rs.report_fields() == {} and rs.wrfout_global_attrs() == {}
    monkeypatch.setenv("GPUWM_RRTMG_FAST", "0")
    assert rs.wrfout_global_attrs() == {} and rs.report_fields() == {}


@pytest.mark.parametrize("name", ["WOOF_MYNN_ZOLRI_SOLVE", "GPUWM_RUC_CANOPY_DRIP", "GPUWM_RUC_GROUND_COVER",
                                  "GPUWM_RUC_SNOW_BOOKS", "GPUWM_RUC_SOIL_BOOKS", "WOOF_START_SIZES",
                                  "WOOF_ICE_SIZE", "WOOF_MYNN_RESOLVED_CLOUD",
                                  "GPUWM_RUC_DRAINAGE", "WOOF_NOAH_PRECIP_HEAT",
                                  "GPUWM_RUC_LEAF_TRANSPIRATION", "GPUWM_RUC_GROUND_VAPOUR", "GPUWM_RUC_LEVEL_HEAT",
                                  "WOOF_NOAH_ICE_SNOW"])
def test_a_surface_fix_turned_off_is_recorded(monkeypatch, name):
    """A run on the fork's give-up value, or on WRF's canopy drip, differed from
    a default run with nothing in its history to say so."""
    monkeypatch.setenv(name, "0")
    assert rs.switches_set() == {name: "0"}
    assert rs.wrfout_global_attrs()[rs.WRFOUT_ATTR] == f"{name}=0"
    monkeypatch.setenv("GPUWM_NUMERICS", "strict")
    rs.door()                                            # strict runs WRF's words anyway
    monkeypatch.setenv(name, "1")
    with pytest.raises(ValueError, match=f"{name}=1 is refused under strict numerics"):
        rs.door()


def test_the_closed_heat_of_ruc_is_recorded_when_it_is_asked_for(monkeypatch):
    monkeypatch.setenv("GPUWM_RUC_HEAT_BOOKS", "0")
    assert rs.switches_set() == {}                       # the default
    monkeypatch.setenv("GPUWM_RUC_HEAT_BOOKS", "1")
    assert rs.wrfout_global_attrs()[rs.WRFOUT_ATTR] == "GPUWM_RUC_HEAT_BOOKS=1"
    monkeypatch.setenv("GPUWM_NUMERICS", "strict")
    with pytest.raises(ValueError, match="GPUWM_RUC_HEAT_BOOKS=1 is refused under strict numerics"):
        rs.door()


def test_a_fix_turned_off_and_the_microphysics_rewrite_are_recorded(monkeypatch):
    """A run on WRF's Thompson limiter, or on WOOF_MICRO_W30, differed from a default run with
    nothing in its history to say so."""
    monkeypatch.setenv("WOOF_THOMPSON_CLOSED", "0")
    assert rs.switches_set() == {"WOOF_THOMPSON_CLOSED": "0"}
    assert rs.wrfout_global_attrs()[rs.WRFOUT_ATTR] == "WOOF_THOMPSON_CLOSED=0"
    monkeypatch.setenv("WOOF_MICRO_W30", "1")
    assert rs.switches_line() == "WOOF_MICRO_W30=1 WOOF_THOMPSON_CLOSED=0"
    monkeypatch.setenv("GPUWM_NUMERICS", "strict")
    with pytest.raises(ValueError, match="WOOF_MICRO_W30=1 is refused under strict numerics"):
        rs.door()
    monkeypatch.setenv("WOOF_MICRO_W30", "0")
    rs.door()                                            # strict runs WRF's limiter anyway
    monkeypatch.setenv("WOOF_THOMPSON_CLOSED", "1")
    with pytest.raises(ValueError, match="WOOF_THOMPSON_CLOSED=1 is refused under strict numerics"):
        rs.door()


def test_a_run_with_switches_on_records_them_as_set(monkeypatch, capsys):
    monkeypatch.setenv("GPUWM_RRTMG_FAST", "1")
    monkeypatch.setenv("WOOF_THOMPSON_FAST_POW", "1")
    monkeypatch.setenv("GPUWM_DYCORE_FAST_ACOUSTIC", "1")
    line = "WOOF_THOMPSON_FAST_POW=1 GPUWM_RRTMG_FAST=1 GPUWM_DYCORE_FAST_ACOUSTIC=1"
    assert rs.switches_line() == line
    rest = " ".join(name for name in rs.FAST_DEFAULT_ENVS if name not in line)
    assert rs.wrfout_global_attrs() == {rs.WRFOUT_ATTR: line, rs.FAST_DEFAULTS_ATTR: rest}
    fields = rs.report_fields()
    assert fields["experimental_switches"] == {"set": {
        "WOOF_THOMPSON_FAST_POW": "1", "GPUWM_RRTMG_FAST": "1", "GPUWM_DYCORE_FAST_ACOUSTIC": "1"}}
    assert (fields["fast_numerics_defaults"]["on"], fields["fast_numerics_defaults"]["taken"]) == (rest.split(), [])
    rs.door()
    rs.door()
    err = capsys.readouterr().err
    assert err.count("note: experimental switches on") == 1 and line in err


def test_every_switch_set_to_its_default_is_a_default_run(monkeypatch, capsys):
    """GPUWM_MYNN_RADIATION_CLOUD=wrf (its default) beside the other switches at 0 was announced
    as experimental switches on and written into report.json and the history as set, so a run
    with every switch named off read as an experimental run."""
    for name in rs.RECORDED_ENVS:
        monkeypatch.setenv(name, rs.DEFAULT_WORDS.get(name, "0"))
    assert rs.switches_set() == {} and rs.record() == {}
    assert rs.WRFOUT_ATTR not in rs.wrfout_global_attrs()
    rs.door()
    assert "experimental switches on" not in capsys.readouterr().err
    monkeypatch.setenv("GPUWM_MYNN_RADIATION_CLOUD", "preserve")
    assert rs.switches_set()["GPUWM_MYNN_RADIATION_CLOUD"] == "preserve"
    assert rs.switches_set()["WOOF_MYNN_W30"] == "0"


def test_the_umbrella_and_a_zero_beside_it_are_recorded_as_set(monkeypatch):
    monkeypatch.setenv("WOOF_FWD_SPEED_ALL", "1")
    monkeypatch.setenv("GPUWM_RRTMG_FAST", "0")
    assert rs.switches_line() == "WOOF_FWD_SPEED_ALL=1 GPUWM_RRTMG_FAST=0"


def test_the_history_carries_the_switches(tmp_path, monkeypatch):
    from woof.io.wrfout import WrfoutWriter

    field = np.zeros((1, 1, 2), dtype=np.float32)

    def write(name):
        path = tmp_path / name
        with WrfoutWriter(path, nx=2, ny=1, nz=1, dx=1000., dy=1000.) as writer:
            writer.write_frame("2000-01-24_12:00:00", {"T2": field[0]})
        with netCDF4.Dataset(path) as dataset:
            return {key: dataset.getncattr(key) for key in dataset.ncattrs()}

    default = write("default.nc")
    assert rs.WRFOUT_ATTR not in default and default[rs.FAST_DEFAULTS_ATTR] == FIVE
    monkeypatch.setenv("WOOF_FAST_DEFAULTS", "0")
    restored = write("restored.nc")
    assert rs.WRFOUT_ATTR not in restored and rs.FAST_DEFAULTS_ATTR not in restored
    monkeypatch.setenv("GPUWM_RRTMG_FAST", "1")
    assert write("fast.nc")[rs.WRFOUT_ATTR] == "GPUWM_RRTMG_FAST=1"


@pytest.mark.parametrize("strict_env", [("GPUWM_WRF_EXACT", "1"), ("GPUWM_NUMERICS", "strict")])
def test_strict_numerics_refuses_every_switch_on_at_the_door(monkeypatch, strict_env):
    monkeypatch.setenv(*strict_env)
    rs.door()  # nothing on: a strict run passes
    monkeypatch.setenv("GPUWM_RRTMG_FAST", "1")
    with pytest.raises(ValueError) as one:
        rs.door()
    assert str(one.value).startswith("GPUWM_RRTMG_FAST=1 is refused under strict numerics")
    assert "\n" not in str(one.value)
    monkeypatch.setenv("WOOF_THOMPSON_FAST_POW", "1")
    monkeypatch.setenv("WOOF_FWD_SPEED_ALL", "1")
    with pytest.raises(ValueError, match="WOOF_FWD_SPEED_ALL=1, WOOF_THOMPSON_FAST_POW=1, "
                                         "GPUWM_RRTMG_FAST=1 are refused under strict numerics"):
        rs.door()


def test_strict_numerics_still_runs_with_a_switch_it_only_ignores(monkeypatch):
    # The three scheduling-only switches are turned off under strict numerics, not refused.
    monkeypatch.setenv("GPUWM_WRF_EXACT", "1")
    for name in rs.INERT_UNDER_STRICT:
        monkeypatch.setenv(name, "1")
    rs.door()
    assert rs.switches_set() == {}


def test_gpuwm_go_refuses_at_its_door_in_one_line_and_writes_nothing(tmp_path, monkeypatch, capsys):
    from woof import cli

    config = tmp_path / "plain.toml"
    config.write_text("# never read: the door refuses first\n", encoding="utf-8")
    outdir = tmp_path / "runs"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GPUWM_WRF_EXACT", "1")
    monkeypatch.setenv("GPUWM_RRTMG_FAST", "1")
    assert cli.main(["go", str(config), "--outdir", str(outdir)]) == 2
    err = capsys.readouterr().err
    refusal = [line for line in err.splitlines() if "refused under strict numerics" in line]
    assert refusal == ["woof go: GPUWM_RRTMG_FAST=1 is refused under strict numerics (--numerics strict / "
                       "GPUWM_WRF_EXACT=1): it changes forecast values; unset it for a strict run"]
    assert "Traceback" not in err
    assert not outdir.exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["plain.toml"]


def test_the_forecast_commands_have_the_door():
    from woof import cli
    assert {"go", "run", "sim", "ensemble"} <= cli.FORECAST_COMMANDS


# --- WOOF_THOMPSON_FAST_POW on a suite that does not read it ------------------------------------

def _cfg(mp, version="wrf_461"):
    return types.SimpleNamespace(mp_physics=mp, thompson_version=version)


def test_fast_pow_on_mp28_is_said_once_and_recorded(monkeypatch, capsys):
    monkeypatch.setenv("WOOF_THOMPSON_FAST_POW", "1")
    fast_pow.check_suite(_cfg(28))
    fast_pow.check_suite(_cfg(28))
    err = capsys.readouterr().err
    assert err.count("WOOF_THOMPSON_FAST_POW=1 is not read by this run (mp_physics = 28") == 1
    assert rs.record()["not_read"] == {
        "WOOF_THOMPSON_FAST_POW": "mp_physics = 28 does not run the classic Thompson unit it rewrites"}


def test_fast_pow_on_the_suite_that_reads_it_says_nothing(monkeypatch, capsys):
    monkeypatch.setenv("WOOF_THOMPSON_FAST_POW", "1")
    fast_pow.check_suite(_cfg(8))
    assert capsys.readouterr().err == "" and rs.record() == {"set": {"WOOF_THOMPSON_FAST_POW": "1"}}


def test_fast_pow_on_the_wrf44_column_route_is_said(monkeypatch, capsys):
    from woof.thompson_generations import CLASSIC_GENERATIONS
    column = [key for key, gen in CLASSIC_GENERATIONS.items() if gen.backend == "column"]
    if not column:
        pytest.skip("no column-route Thompson generation in this tree")
    monkeypatch.setenv("WOOF_THOMPSON_FAST_POW", "1")
    fast_pow.check_suite(_cfg(8, column[0]))
    assert "WRF 4.4 column route" in capsys.readouterr().err


@pytest.mark.parametrize("strict_env", [("GPUWM_WRF_EXACT", "1"), ("GPUWM_NUMERICS", "strict")])
def test_fast_pow_on_mp28_is_refused_by_name_under_strict(monkeypatch, strict_env):
    monkeypatch.setenv(*strict_env)
    if strict_env[0] == "GPUWM_WRF_EXACT":
        monkeypatch.setattr(exact, "ENABLED", True)
    monkeypatch.setenv("WOOF_THOMPSON_FAST_POW", "1")
    with pytest.raises(ValueError, match="WOOF_THOMPSON_FAST_POW=1 is refused under strict numerics"):
        fast_pow.check_suite(_cfg(28))


def test_fast_pow_by_default_on_mp28_is_recorded_not_said(monkeypatch, capsys):
    fast_pow.check_suite(_cfg(28))
    assert capsys.readouterr().err == "" and rs.record() == {}
    found = rs.report_fields()["fast_numerics_defaults"]
    assert found["not_read"] == {
        "WOOF_THOMPSON_FAST_POW": "mp_physics = 28 does not run the classic Thompson unit it rewrites"}
    assert "WOOF_THOMPSON_FAST_POW" not in found["on"]
    assert "WOOF_THOMPSON_FAST_POW" not in rs.wrfout_global_attrs()[rs.FAST_DEFAULTS_ATTR]
    fast_pow.check_suite(_cfg(8))
    assert capsys.readouterr().err == ""


def test_under_the_umbrella_alone_nothing_is_said(monkeypatch, capsys):
    monkeypatch.setenv("WOOF_FWD_SPEED_ALL", "1")
    fast_pow.check_suite(_cfg(28))
    assert capsys.readouterr().err == ""


def test_both_forecast_runners_ask_before_the_first_step():
    import inspect
    from woof import prepared_domain_tree_forecast as tree
    from woof import prepared_single_domain_forecast as single

    single_source = inspect.getsource(single.run_prepared_forecast)
    assert "_fast_pow_check_suite(cfg)" in single_source
    assert single_source.index("_fast_pow_check_suite(cfg)") < single_source.index("model = ExperimentState(")
    tree_source = inspect.getsource(tree.run_prepared_tree)
    assert "thompson_fast_pow.check_suite(exp.domains[0].run)" in tree_source


def test_the_report_fields_are_json(monkeypatch):
    monkeypatch.setenv("GPUWM_RRTMG_FAST", "1")
    monkeypatch.setenv("WOOF_THOMPSON_FAST_POW", "1")
    fast_pow.check_suite(_cfg(28))
    assert json.loads(json.dumps(rs.report_fields()))["experimental_switches"]["not_read"]

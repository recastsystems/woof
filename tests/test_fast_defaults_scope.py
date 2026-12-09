"""The fast numerics defaults apply in WOOF-ArWen's own doors only; a program importing the engine's physics keeps 3.0.12's.

THE BREAKAGE THIS PREVENTS (3.0.13 cut, 8 Dec 2026): 26dc69ddbd made five fast parts the default of fast numerics,
decided for the whole process from the environment alone.  Published woof hex 0.7.5 imports the engine's physics
directly (its ArWen physics arm runs the engine's legacy RRTMG; its MPAS shortwave subclasses the engine's): with
3.0.13 its forecasts took the fast parts where 3.0.12 ran the ordinary arithmetic, and changed words (or stopped, see
tests/test_rrtmg_fast_sw_own_kernels.py) with nothing asked.  The defaults now apply only in a process that entered
one of WOOF-ArWen's doors (regional_speed.arwen_door_scope): the ``woof`` command, the prepared runners' command lines
and the library entry points run_prepared_forecast and run_prepared_tree.
"""
from __future__ import annotations

import inspect
import os

import pytest

from woof.core import dycore_fast, regional_speed as rs, rrtmg_fast, thompson_fast_pow


@pytest.fixture(autouse=True)
def _outside_any_door(monkeypatch):
    from woof import numerics
    monkeypatch.setattr(numerics, "_mode", None)
    for name in (*rs.RECORDED_ENVS, rs.FAST_DEFAULTS_ENV, "GPUWM_WRF_EXACT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setattr(rs, "_DEFAULT_NOT_READ", {})
    monkeypatch.setattr(rs, "_DEFAULT_TAKEN", set())


def _parts_on():
    return {
        "GPUWM_RRTMG_FAST": rrtmg_fast.enabled(),
        "WOOF_THOMPSON_FAST_POW": thompson_fast_pow.enabled(),
        "GPUWM_DYCORE_FAST_ACOUSTIC": dycore_fast.acoustic_enabled(),
        "GPUWM_DYCORE_FAST_ADVECTION": dycore_fast.advection_enabled(),
        "GPUWM_DYCORE_FAST_DEFORMATION": dycore_fast.deformation_enabled(),
    }


def test_a_process_outside_arwens_doors_runs_none_of_the_five():
    assert set(_parts_on()) == set(rs.FAST_DEFAULT_ENVS)
    assert not any(_parts_on().values())
    assert all(rs.requested_by(name) is None for name in rs.FAST_DEFAULT_ENVS)
    assert rs.fast_defaults_record() == {}
    assert rs.FAST_DEFAULTS_ATTR not in rs.wrfout_global_attrs()
    assert rs.FAST_DEFAULTS_ENV not in os.environ


def test_a_switch_named_still_reaches_a_program_outside_the_doors(monkeypatch):
    monkeypatch.setenv("GPUWM_RRTMG_FAST", "1")
    assert rrtmg_fast.enabled()
    assert not thompson_fast_pow.enabled()


def test_entering_a_door_turns_the_five_on_and_keeps_a_restore(monkeypatch):
    rs.arwen_door_scope()
    assert os.environ[rs.FAST_DEFAULTS_ENV] == "1"
    assert all(_parts_on().values())
    monkeypatch.setenv(rs.FAST_DEFAULTS_ENV, "0")
    rs.arwen_door_scope()
    assert os.environ[rs.FAST_DEFAULTS_ENV] == "0"
    assert not any(_parts_on().values())


def test_strict_numerics_inside_a_door_keeps_the_ordinary_parts(monkeypatch):
    rs.arwen_door_scope()
    monkeypatch.setenv("GPUWM_NUMERICS", "strict")
    assert not any(_parts_on().values())


def test_the_forecast_door_enters_the_scope():
    rs.door()
    assert os.environ[rs.FAST_DEFAULTS_ENV] == "1"


def test_every_gpuwm_command_enters_the_scope():
    from woof import cli
    with pytest.raises(SystemExit):
        cli._dispatch_argv(["--help"])
    assert os.environ[rs.FAST_DEFAULTS_ENV] == "1"


@pytest.mark.parametrize("module, name", [
    ("woof.prepared_single_domain_forecast", "run_prepared_forecast"),
    ("woof.prepared_domain_tree_forecast", "run_prepared_tree"),
])
def test_the_library_forecast_entry_points_enter_the_scope(module, name):
    import importlib
    source = inspect.getsource(getattr(importlib.import_module(module), name))
    body = source.split('"""', 2)[2]
    first = [line.strip() for line in body.splitlines() if line.strip() and not line.strip().startswith("#")][:2]
    assert first == ["from woof.core import regional_speed as _regional_speed",
                     "_regional_speed.arwen_door_scope()"], first

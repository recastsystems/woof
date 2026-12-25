"""The fast numerics defaults apply in WOOF-ArWen's own doors only; a program importing the engine's physics keeps 3.0.12's.

THE BREAKAGE THIS PREVENTS (3.0.13 cut, 8 Dec 2026): 26dc69ddbd made five fast parts the default of fast numerics,
decided for the whole process from the environment alone.  Published woof hex 0.7.5 imports the engine's physics
directly (its ArWen physics arm runs the engine's legacy RRTMG; its MPAS shortwave subclasses the engine's): with
3.0.13 its forecasts took the fast parts where 3.0.12 ran the ordinary arithmetic, and changed words (or stopped, see
tests/test_rrtmg_fast_sw_own_kernels.py) with nothing asked.  The defaults now apply only in a process that entered
one of WOOF-ArWen's doors (regional_speed.arwen_door_scope): the ``woof`` command, the prepared runners' command lines
and the library entry points run_prepared_forecast, run_prepared_tree and woof.ad.regional.attach.
"""
from __future__ import annotations

import inspect
import os

import pytest

from conftest import CUPY_INSTALLED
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
    from woof.core import nest_interp, thompson_f32
    own = {
        "GPUWM_RRTMG_FAST": rrtmg_fast.enabled(),
        "WOOF_THOMPSON_FAST_POW": thompson_fast_pow.enabled(),
        "WOOF_THOMPSON_F32": thompson_f32.enabled(),
        "GPUWM_DYCORE_FAST_ACOUSTIC": dycore_fast.acoustic_enabled(),
        "GPUWM_DYCORE_FAST_ADVECTION": dycore_fast.advection_enabled(),
        "GPUWM_DYCORE_FAST_DEFORMATION": dycore_fast.deformation_enabled(),
        "GPUWM_DYCORE_FAST_SLOW": dycore_fast.slow_enabled(),
        "GPUWM_NEST_FAST_INTERP": nest_interp.fast_interp_enabled(),
        rs.LES_FAST_LIBM_ENV: rs.les_fast_libm_enabled(),
    }
    return own | {name: rs._switch_enabled(name) for name in rs.ALL_SUBSWITCH_ENVS}


def test_a_process_outside_arwens_doors_runs_none_of_the_parts():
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


def test_entering_a_door_turns_every_part_on_and_keeps_a_restore(monkeypatch):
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


@pytest.fixture
def _attach_without_a_card(monkeypatch):
    """``regional.attach()`` with the parts that need a card, or that would stay attached in this process, stood in."""
    # Not importorskip("cupy"): conftest would mark the whole file as card tests, and Stage 1 would run none of it.
    if not CUPY_INSTALLED:
        pytest.skip("no CuPy in this install")
    from woof.ad import observer
    from woof.ad.regional import proven, session
    from woof.core import ad_seams
    monkeypatch.setitem(session._SESSION, "recorder", None)
    monkeypatch.setattr(proven, "require", lambda *a, **k: None)
    monkeypatch.setattr(session, "_loaders_untouched", lambda: True)
    monkeypatch.setattr(session, "load_handlers", lambda: ({}, None, {}))
    monkeypatch.setattr(observer, "attach", lambda rec: None)
    monkeypatch.setattr(ad_seams, "attach", lambda handler: None)
    from woof.ad.regional import seams
    monkeypatch.setattr(seams, "set_recorder", lambda rec: None)
    return session


@pytest.mark.parametrize("entry", ["pytorch_front", "python_api"])
def test_the_adjoints_library_entries_run_the_plain_forecasts_thompson(monkeypatch, _attach_without_a_card, entry):
    """Breakage this prevents (3.0.16 cut): ``python -m woof.ad.torch.check`` and a Python program using the regional
    adjoint enter no ``woof`` command, so their process had no mark and ran WRF's Thompson limiter, while a plain
    forecast runs the closed one: G1 failed by 353,649 and 355,552 bytes (storm32-radstep, 1 and 6 steps)."""
    from woof.ad.regional.families.thompson_mp import handlers
    from woof.ad.regional.gates import reference_environment
    from woof.core import thompson_closed
    from woof.core.kernels import module_source
    monkeypatch.delenv(thompson_closed.ENV, raising=False)
    assert thompson_closed.enabled() is False                    # an unmarked process: WRF's limiter
    rs.arwen_door_scope()                                        # a forecast's door
    forecast = module_source("thompson")                         # what a plain forecast compiles
    monkeypatch.delenv(rs.FAST_DEFAULTS_ENV)
    assert module_source("thompson") != forecast
    if entry == "pytorch_front":
        from woof.ad.torch import registry
        registry.get("arwen-regional").prepare()                 # what EngineModel calls first
    else:
        _attach_without_a_card.attach()
    assert module_source("thompson") == forecast and handlers._form() == "closed"
    for name, value in reference_environment().items():          # and the G1 reference process compiles the same
        if name == rs.FAST_DEFAULTS_ENV:
            monkeypatch.setenv(name, value)
    assert module_source("thompson") == forecast


def test_the_adjoints_reference_process_compiles_what_the_recorded_one_does(monkeypatch):
    """Breakage this prevents (3.0.20 cut): the limit on freezing rain in Noah was on in the reference process of the
    adjoint's checks and off under the tape, so ``python -m woof.ad.torch.check`` failed G1 by 330,670 bytes.
    The saturation fits written about -60 C did the same: 350,298 bytes on storm32-radstep, 6 steps."""
    from woof.ad.regional.gates import reference_environment
    from woof import fp32
    from woof.core import kernels, launch_observer
    names = sorted(p.stem for p in kernels._KDIR.glob("*.cu") if p.stem not in kernels._HEADERS_NEED_INT_DEFINES)

    def texts():
        out = {}
        for name in names:
            try:
                out[name] = fp32.source_for(kernels.module_source(name))     # as the compiler gets it
            except (KeyError, ValueError, FileNotFoundError, RuntimeError):     # not a unit on its own
                pass
        return out

    rs.arwen_door_scope()
    plain = texts()
    monkeypatch.setattr(launch_observer, "OBSERVER", object())
    recorded = texts()
    monkeypatch.setattr(launch_observer, "OBSERVER", None)
    assert plain["noah"] != recorded["noah"] and len(recorded) > 100
    for name, value in reference_environment().items():
        monkeypatch.setenv(name, value)
    reference = texts()
    assert [name for name in recorded if reference.get(name) != recorded[name]] == []


def test_attaching_keeps_a_setting_the_user_made(monkeypatch, _attach_without_a_card):
    from woof.core import thompson_closed
    monkeypatch.setenv(rs.FAST_DEFAULTS_ENV, "0")
    monkeypatch.setenv(thompson_closed.ENV, "0")
    _attach_without_a_card.attach()
    assert os.environ[rs.FAST_DEFAULTS_ENV] == "0" and thompson_closed.enabled() is False


def test_attaching_after_a_kernel_loaded_is_refused_and_leaves_the_process_unmarked(monkeypatch, _attach_without_a_card):
    """A program that steps the engine first has WRF limiter kernels loaded: marking it then would mix two limiters in
    one process, so ``attach()`` refuses by name before it marks."""
    from woof.core import thompson_closed
    monkeypatch.delenv(thompson_closed.ENV, raising=False)
    monkeypatch.setattr(_attach_without_a_card, "_loaders_untouched", lambda: False)
    with pytest.raises(RuntimeError, match="must run before the first model step"):
        _attach_without_a_card.attach()
    assert rs.FAST_DEFAULTS_ENV not in os.environ and thompson_closed.enabled() is False

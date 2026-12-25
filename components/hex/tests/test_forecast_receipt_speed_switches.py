"""The forecast receipt names the speed switches a user set (0.7.10 card proof).

THE GAP THIS CLOSES: a 120 km gfs_v17 run with WOOF_HEX_FAST_WAVE5=1 (woof hex 0.7.10 wheel) named the switch in no
receipt and no log line, although turbo_controls says the switches outside the front door are recorded in a run's
receipt when set.  A plain run, the binary32 default's own words included, keeps the receipt it wrote before.
"""
from __future__ import annotations

import json
import os

import pytest

from woof.hex import turbo_controls as tc
from test_forecast_door import (  # noqa: F401  (the door tests' autouse seams: card, architecture, seam pin)
    _namespace, _proven_architecture, _reference_card, _registry, _satisfied_seam_pin, door,
)


def _receipt(tmp_path, monkeypatch, environ):
    for name in [n for n in list(os.environ) if n.startswith(("GPUWM_", "WOOF_", "ARWEN_"))]:
        monkeypatch.delenv(name, raising=False)
    for name, value in environ.items():
        monkeypatch.setenv(name, value)
    request = door.resolve_request(_namespace(tmp_path), registry=_registry())
    receipt = door.build_receipt(request=request, admission=None, bind_receipt=None, driver_receipt=None,
                                 history=[], driver_argv=[], seconds=0.0, status="passed")
    json.dumps(receipt, sort_keys=True, allow_nan=False)
    return receipt


def _default(suite="hrrrv5", **user):
    env = dict(user)
    assert tc.apply_fast_default(suite, env) is True
    return env


def _gfs_v17_default(**user):
    env = dict(user)
    assert tc.apply_gfs_v17_fast_default("gfs_v17", env) is True
    return env


def test_a_wave5_run_names_the_switch_in_its_receipt(tmp_path, monkeypatch):
    receipt = _receipt(tmp_path, monkeypatch, _gfs_v17_default(WOOF_HEX_FAST_WAVE5="1"))
    switches = receipt["speed_switches"]
    assert switches["WOOF_HEX_FAST_WAVE5"] == "1"
    assert switches[tc.GFS_V17_FAST_DEFAULT_MARK] == "1" and switches["GPUWM_FWD_SPEED"] == "1"


@pytest.mark.parametrize("environ", [
    {},                                   # nothing set
    _gfs_v17_default(),                   # the binary32 default the door sets itself
    _default(),
    {"WOOF_HEX_NUMERICS": "fast", "CUDA_VISIBLE_DEVICES": "0", "WOOF_HEX_HISTORY_CODEC": "deflate-fast"},
    {"WOOF_HEX_GFS_V17_FAST_DEFAULT": "0"},
])
def test_a_run_with_no_speed_switch_set_writes_the_receipt_it_wrote_before(tmp_path, monkeypatch, environ):
    assert "speed_switches" not in _receipt(tmp_path, monkeypatch, environ)


@pytest.mark.parametrize("name, value", [
    ("WOOF_HEX_HISTORY_WRITER_NICE", "10"),   # outside the front door
    ("WOOF_HEX_FAST_DYCORE", "1"),            # a front-door member
    ("WOOF_HEX_FAST_NATIVE_MATH", "0"),       # a fast part of the default, switched off by name
    ("WOOF_HEX_FAST_TRANSPORT_BUDGET_MB", "512"),
])
def test_each_kind_of_speed_switch_is_recorded(tmp_path, monkeypatch, name, value):
    receipt = _receipt(tmp_path, monkeypatch, _gfs_v17_default(**{name: value}))
    assert receipt["speed_switches"][name] == value


def test_the_default_held_off_is_recorded(tmp_path, monkeypatch):
    receipt = _receipt(tmp_path, monkeypatch, {"WOOF_HEX_FAST_DEFAULT": "0"})
    assert receipt["speed_switches"]["WOOF_HEX_FAST_DEFAULT"] == "0"

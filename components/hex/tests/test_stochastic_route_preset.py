"""The RRFS v2 SPPT preset reaches an hrrrv5 run through the forecast door.

THE BREAKAGE THESE PREVENT (scout run, 7 Dec 2026, 3 km hrrrv5 regional from RRFS 2026-12-07T00, --sppt --skeb):
the run's stochastic receipt carried the hex defaults (amplitude 0.5, 500 km, sppt_scales [], logit false,
taper 18-25 km), not NOAA's RRFS v2 settings that the RRFS route documents.  Two causes: the runtime chose the base
by ``table_key == 'mpasphys_rrfs'`` while hrrrv5 runs on the ``mpasphys_rrfs_44c0849`` row, and a roster member's
options (``member_options``) were a full configuration whose every key overrode any base.
"""

import json
from dataclasses import asdict
from pathlib import Path

import pytest

from woof.hex.stochastic import (RRFS_V2_ENSEMBLE, StochasticConfig, member_options, noaa_length, resolve_options)

PRESET_SCALES = [[0.8, noaa_length(450000.0), 21600.0, 53]]


def _forecast_arguments(*argv):
    from woof.hex.cli import _fold_stochastic_switches, build_parser
    arguments = build_parser("forecast").parse_args(["forecast", "--mesh", "x1.2562", *argv])
    _fold_stochastic_switches(arguments)
    return arguments


def _route(arguments):
    from woof.hex.forecast_door import PHYSICS_MODE_DEFAULT
    from woof.hex.mpasphys.forecast_v842 import native_route
    config, _text = native_route(arguments, default_mode=PHYSICS_MODE_DEFAULT)
    return config


def _preset(config):
    return (config["sppt_scales"], config["logit"], config["surface_limit"],
            config["top_start_m"], config["top_end_m"], config["interval_s"])


def test_a_roster_members_options_keep_the_route_base():
    """A member of an ensemble (SPPT+SKEB on by default) still takes the route's base."""
    member = member_options(3, seed=53, ensemble_size=14)
    resolved = resolve_options(json.dumps(member), base=RRFS_V2_ENSEMBLE)
    assert resolved.sppt and resolved.skeb and resolved.member == 3
    assert [list(s) for s in resolved.sppt_scales] == PRESET_SCALES
    assert resolved.logit and (resolved.top_start_m, resolved.top_end_m) == (15000.0, 27000.0)


def test_member_options_without_a_base_resolve_as_before():
    """The WOOF-ArWen route (no base): a member resolves to exactly the configuration member_options used to return."""
    for kwargs in (dict(), dict(ensemble_size=14), dict(ensemble_size=2, skeb=False, amplitude=0.3, seed=71)):
        before = asdict(StochasticConfig(**{**dict(sppt=kwargs.get("ensemble_size", 1) > 1,
                                                   skeb=kwargs.get("ensemble_size", 1) > 1, member=5, seed=53),
                                            **{k: v for k, v in kwargs.items() if k != "ensemble_size"}}))
        assert asdict(resolve_options(json.dumps(member_options(5, **kwargs)))) == before


def test_every_rrfs_suite_row_takes_the_preset_and_no_other_row_does():
    from woof.hex.mpasphys.forecast_v842 import suite_route_providers
    from woof.hex.stochastic import route_base
    rows = [key for key, _row in suite_route_providers()]
    assert "mpasphys_rrfs_44c0849" in rows and "mpasphys_v842" in rows
    for key in rows:
        assert (route_base(key) is RRFS_V2_ENSEMBLE) == key.startswith("mpasphys_rrfs"), key
    assert route_base(None) is None


def test_hrrrv5_runs_on_a_row_the_runtime_takes_the_preset_for():
    """hrrrv5's own row (the door's native_route) is one the runtime gives NOAA's settings."""
    from woof.hex.stochastic import route_options
    config = _route(_forecast_arguments("--physics-suite", "hrrrv5", "--sppt"))
    assert config.table_key == "mpasphys_rrfs_44c0849"
    resolved = json.loads(route_options('{"sppt": true}', None, table_key=config.table_key).json())
    assert _preset(resolved) == (PRESET_SCALES, True, True, 15000.0, 27000.0, 0.0)


def test_the_door_binds_the_preset_once_before_admission_on_hrrrv5():
    """--sppt --skeb on hrrrv5: the door's final configuration (priced and handed to the runtime) is NOAA's."""
    from woof.hex.forecast_door import bind_route_stochastic, stochastic_array_bytes
    arguments = _forecast_arguments("--physics-suite", "hrrrv5", "--sppt", "--skeb", "--stochastic", '{"member": 3}')
    sparse = arguments.stochastic
    bind_route_stochastic(arguments, _route(arguments))
    bound = json.loads(arguments.stochastic)
    assert [list(s) for s in bound["sppt_scales"]] == PRESET_SCALES
    assert bound["logit"] is True and (bound["top_start_m"], bound["top_end_m"]) == (15000.0, 27000.0)
    assert bound["sppt"] and bound["skeb"] and bound["member"] == 3
    # The runtime's own resolve of what the door hands it is the same configuration (resolved once).
    from woof.hex.stochastic import route_options
    assert route_options(arguments.stochastic, None, table_key="mpasphys_rrfs_44c0849").json() == arguments.stochastic
    # Memory is priced from the final configuration: the preset's second pattern process is charged.
    assert stochastic_array_bytes(30120, arguments.stochastic, levels=59) > stochastic_array_bytes(
        30120, sparse, levels=59)


def test_a_namelist_or_json_value_still_wins_over_the_preset():
    from woof.hex.forecast_door import bind_route_stochastic
    arguments = _forecast_arguments("--physics-suite", "hrrrv5", "--sppt",
                                    "--stochastic", '{"logit": false, "top_end_m": 26000.0}')
    bind_route_stochastic(arguments, _route(arguments))
    bound = json.loads(arguments.stochastic)
    assert bound["logit"] is False and bound["top_end_m"] == 26000.0
    assert [list(s) for s in bound["sppt_scales"]] == PRESET_SCALES


@pytest.mark.parametrize("argv", [
    ("--physics-suite", "hrrrv5"),                                    # stochastic off on the RRFS route
    ("--physics-suite", "hrrrv5", "--no-sppt", "--no-skeb"),
    ("--physics-suite", "convection_permitting", "--sppt"),           # the MPAS-A row: no base
])
def test_off_and_other_rows_are_left_as_given(argv):
    from woof.hex.forecast_door import bind_route_stochastic
    arguments = _forecast_arguments(*argv)
    given = arguments.stochastic
    bind_route_stochastic(arguments, _route(arguments))
    if "--sppt" in argv and "convection_permitting" in argv:
        # Resolved without a base: the configuration the runtime resolved before.
        assert json.loads(arguments.stochastic) == json.loads(resolve_options(given).json())
    else:
        assert arguments.stochastic == given


def test_the_runtime_resolves_with_the_route_base_by_row_prefix():
    """runtime_v842 chooses the base through stochastic.route_options, never an equality on one row name."""
    source = (Path(__import__("woof.hex.mpasphys.runtime_v842", fromlist=["x"]).__file__)).read_text()
    assert "== 'mpasphys_rrfs'" not in source
    assert "route_options(" in source


@pytest.mark.parametrize("value", ["off", "none", "notjson", ""])
def test_a_stochastic_value_that_is_not_json_is_refused_at_the_door_in_one_line(value):
    """THE BREAKAGE THIS PREVENTS: the door let ``--stochastic off`` through and the runtime stopped after the card
    was granted with only "Expecting value: line 1 column 1 (char 0)"."""
    from woof.hex.forecast_door import bind_route_stochastic
    arguments = _forecast_arguments("--physics-suite", "hrrrv5", "--stochastic", value)
    with pytest.raises(ValueError) as refused:
        bind_route_stochastic(arguments, _route(arguments))
    text = str(refused.value)
    assert len(text.splitlines()) == 1 and text.startswith(f"--stochastic {value!r} is not a JSON object")


def test_switches_over_a_stochastic_value_that_is_not_json_are_refused_in_one_line():
    from woof.hex.cli import _fold_stochastic_switches, build_parser
    arguments = build_parser("forecast").parse_args(["forecast", "--mesh", "x1.2562", "--sppt", "--stochastic", "off"])
    with pytest.raises(ValueError, match=r"^--stochastic 'off' is not a JSON object"):
        _fold_stochastic_switches(arguments)


class _Bound(Exception):
    pass


def test_the_forecast_door_itself_binds_the_preset_before_the_card_is_asked(monkeypatch):
    """The door's own MPAS-route path (not only the helper) hands the admission and the runtime NOAA's settings.

    THE BREAKAGE THIS PREVENTS: with the ``bind_route_stochastic`` call removed from ``_run_forecast`` every other
    test here still passed, while the card was priced from the sparse switches (no preset pattern process)."""
    import woof.hex.analysis_door as analysis_door
    import woof.hex.forecast_door as door
    seen = {}

    def stop(*_args, **_kwargs):
        seen["stochastic"] = arguments.stochastic
        raise _Bound()

    monkeypatch.setattr(analysis_door, "resolve_analysis", lambda *_a, **_k: None)
    monkeypatch.setattr(door, "require_forecast_inputs", lambda *_a, **_k: ())
    monkeypatch.setattr(door, "mpas_route_codec_refusal", stop)
    monkeypatch.setattr(door, "ngw_mpas_route_refusal", lambda *_a, **_k: None)
    arguments = _forecast_arguments("--physics-suite", "hrrrv5", "--sppt", "--skeb", "--stochastic", '{"member": 3}')
    with pytest.raises(_Bound):
        door._run_forecast(arguments)
    bound = json.loads(seen["stochastic"])
    assert [list(s) for s in bound["sppt_scales"]] == PRESET_SCALES and bound["logit"] is True
    assert bound["member"] == 3 and bound["sppt"] and bound["skeb"]


_CARD = {"name": "NVIDIA GeForce RTX 5090", "free": 31_000 * 2**20, "total": 32_607 * 2**20, "sms": 170,
         "threads": 1536}


def _priced_members(monkeypatch, module, target):
    """Capture the per-member stochastic bytes a pricing site hands the co-tenancy decision."""
    seen = {}

    def capture(*_args, **kwargs):
        seen["additional"] = tuple(kwargs["member_additional_bytes"])
        raise _Bound()

    monkeypatch.setattr(module, target, capture)
    return seen


def test_the_roster_and_the_planner_price_an_hrrrv5_member_with_the_preset(monkeypatch):
    """THE BREAKAGE THIS PREVENTS: both pricing sites (``multi_member.admit_suite_group`` and
    ``global_ensemble.memory_group_limit``) charged a member's sparse options without the route's base, so a group was
    priced without the preset's second pattern process; with the row dropped from either site every other test passed."""
    from types import SimpleNamespace
    import woof.hex.device_admission as admission
    import woof.hex.forecast_door as door
    from woof.hex import global_ensemble, multi_member
    from woof.hex.stochastic import route_options

    argv = ["forecast", "--mesh", "x1.2562", "--physics-suite", "hrrrv5"]
    row = multi_member.argv_physics_table_key(argv)
    assert row == "mpasphys_rrfs_44c0849"
    member = member_options(3, ensemble_size=14)
    preset = door.stochastic_array_bytes(30120, route_options(json.dumps(member), table_key=row).json(), levels=59)
    assert preset > door.stochastic_array_bytes(30120, json.dumps(member), levels=59)

    monkeypatch.setattr(global_ensemble, "_probe_cards", lambda *_a, **_k: [dict(_CARD)])
    seen = _priced_members(monkeypatch, admission, "co_tenancy_limits")
    value = {"mesh": {"cells": 30120}, "vertical": {"n_vert_levels": 59}, "members": [{"stochastic": member}] * 2,
             "commands": {"forecast": argv}}
    with pytest.raises(_Bound):
        global_ensemble.memory_group_limit(value, SimpleNamespace(devices=None))
    assert seen["additional"] == (preset, preset)

    arguments = _forecast_arguments("--physics-suite", "hrrrv5")
    arguments.stochastic = member
    monkeypatch.setattr(multi_member, "_member_cells", lambda _member: 30120)
    monkeypatch.setattr(door, "_vertical_interfaces", lambda _path: 60)
    arguments.init = "init.nc"
    seen = _priced_members(monkeypatch, admission, "admit_co_tenancy")
    with pytest.raises(_Bound):
        multi_member.admit_suite_group([("a", arguments), ("b", arguments)], None)
    assert seen["additional"] == (preset, preset)


def test_the_run_seed_moves_the_preset_scale_and_the_default_seed_keeps_it():
    """THE BREAKAGE THIS PREVENTS: on hrrrv5 with SPPT alone (SKEB off, as NOAA runs it) the preset's scale kept seed 53,
    so ``--stochastic-seed`` 53, 71 and 9999 gave one pattern stream; without the base the seed always changed it."""
    from dataclasses import replace
    from woof.hex.stochastic import route_options
    row = "mpasphys_rrfs_44c0849"

    def scale_streams(seed):
        config = route_options(json.dumps({"sppt": True, "member": 3, "seed": seed}), table_key=row)
        return [replace(config, length_m=length, time_s=tau, seed=scale_seed, sppt_scales=()).member_seed
                for _amplitude, length, tau, scale_seed in config.sppt_scales], config

    default, config = scale_streams(53)
    assert [list(s) for s in config.sppt_scales] == PRESET_SCALES        # the published preset, unchanged
    assert len({tuple(scale_streams(seed)[0]) for seed in (53, 71, 9999)}) == 3
    moved = route_options(json.dumps({"sppt": True, "seed": 71}), table_key=row)
    assert [list(s) for s in moved.sppt_scales] == [[*PRESET_SCALES[0][:3], 71]]
    assert route_options(moved.json(), table_key=row) == moved          # still resolved once
    explicit = route_options(json.dumps({"sppt": True, "seed": 71, "sppt_scales": [[0.8, 450000.0, 21600.0, 5]]}),
                             table_key=row)
    assert [list(s) for s in explicit.sppt_scales] == [[0.8, 450000.0, 21600.0, 5]]   # an explicit scale still wins
    assert route_options(json.dumps({"sppt": True, "seed": 71}), table_key="mpasphys_v842").sppt_scales == ()

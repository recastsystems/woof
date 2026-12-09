# SPDX-License-Identifier: Apache-2.0
"""--ocean-mode coupled (experimental): the door's flags, its environment, its refusals, and that
a run without it sees nothing new. CPU only; the coupled run itself is the card case."""
from __future__ import annotations

import json
import os
from types import SimpleNamespace

import pytest

from woof.hex import ocean_mixed_layer, ocean_pwp


def _args(**kw):
    base = dict(ocean_mode=None, pwp_options=None, pwp_profile=None, ice_owner=None, pwp_analysis=None,
                pwp_analysis_source="hycom")
    base.update(kw)
    return SimpleNamespace(**base)


def _env_keys():
    from woof.hex.ocean_coupled import ENV
    return ("WOOF_HEX_OCEAN_MODE", ENV)


def test_without_the_mode_the_environment_is_untouched(monkeypatch):
    for k in _env_keys():
        monkeypatch.delenv(k, raising=False)
    before = dict(os.environ)
    with ocean_pwp.forecast_environment(_args()):
        assert dict(os.environ) == before
    assert dict(os.environ) == before


def test_coupled_options_without_the_mode_are_refused(tmp_path):
    grid = tmp_path / "g.npz"
    grid.write_bytes(b"x")
    with pytest.raises(ValueError, match="require --ocean-mode coupled"):
        with ocean_pwp.forecast_environment(_args(coupled_ocean_grid=grid)):
            pass


def test_the_mode_needs_its_ocean(tmp_path):
    with pytest.raises(ValueError, match="--coupled-ocean-grid"):
        with ocean_pwp.forecast_environment(_args(ocean_mode="coupled")):
            pass


def test_the_mode_writes_one_json_object_and_restores(tmp_path, monkeypatch):
    from woof.hex.ocean_coupled import ENV, options

    for k in _env_keys():
        monkeypatch.delenv(k, raising=False)
    grid, init = tmp_path / "g.npz", tmp_path / "i.npz"
    grid.write_bytes(b"g")
    init.write_bytes(b"i")
    a = _args(ocean_mode="coupled", coupled_ocean_grid=grid, coupled_ocean_init=init, coupled_ocean_seconds=900.0,
              coupled_ocean_device=1, coupled_ocean_sst_match=True)
    with ocean_pwp.forecast_environment(a):
        assert os.environ["WOOF_HEX_OCEAN_MODE"] == "coupled"
        assert ocean_mixed_layer.mode() == "coupled"
        assert ocean_pwp.hex_owns_ice()
        value = json.loads(os.environ[ENV])
        assert value == {"grid": str(grid.resolve()), "init": str(init.resolve()), "coupling_seconds": 900.0,
                         "device": 1, "sst_match": True}
        got = options()
        assert got["device"] == 1 and got["subcells"] == 6 and got["sst_match"] is True
    assert ENV not in os.environ and "WOOF_HEX_OCEAN_MODE" not in os.environ


def test_the_start_keeps_the_ocean_start_sst_unless_asked(monkeypatch, tmp_path):
    """The start match is opt-in: without --coupled-ocean-sst-match the ocean keeps its own start SST."""
    from woof.hex.ocean_coupled import ENV, options

    grid, init = tmp_path / "g.npz", tmp_path / "i.npz"
    grid.write_bytes(b"g")
    init.write_bytes(b"i")
    monkeypatch.setenv(ENV, json.dumps({"grid": str(grid), "init": str(init)}))
    assert options()["sst_match"] is False


def test_options_refuse_a_missing_file(monkeypatch, tmp_path):
    from woof.hex.ocean_coupled import ENV, CoupledOceanRefusal, options

    monkeypatch.setenv(ENV, json.dumps({"grid": str(tmp_path / "nope.npz"), "init": str(tmp_path / "nope2.npz")}))
    with pytest.raises(CoupledOceanRefusal, match="is not a file"):
        options()
    monkeypatch.setenv(ENV, json.dumps({"grid": "a", "init": "b", "colour": "red"}))
    with pytest.raises(CoupledOceanRefusal, match="must be an object"):
        options()


def test_mode_selector(monkeypatch):
    monkeypatch.setenv("WOOF_HEX_OCEAN_MODE", "coupled")
    assert ocean_mixed_layer.mode() == "coupled"
    monkeypatch.setenv("WOOF_HEX_OCEAN_MODE", "slab")
    with pytest.raises(ValueError, match="coupled"):
        ocean_mixed_layer.mode()


def test_a_mesh_that_does_not_cover_the_ocean_is_refused():
    """A regional mesh would drive the whole ocean from its edge cells; a global one feeds a sliver."""
    from woof.hex.ocean_coupled import MAX_NEAREST_FED_SHARE, coverage_refusal

    wet = 3.6e14
    # 60 km hex on the 1 degree tripolar grid, measured 30 Nov: 7.5e10 m2 fed from the nearest owned cell
    assert coverage_refusal({"wet_area_m2": wet, "ocean_cells_fed_from_nearest_owned_area_m2": 7.5e10}) is None
    regional = coverage_refusal({"wet_area_m2": wet, "ocean_cells_fed_from_nearest_owned_area_m2": 0.9 * wet})
    assert regional is not None and "regional mesh" in regional and "90.0 %" in regional
    edge = MAX_NEAREST_FED_SHARE * wet
    assert coverage_refusal({"wet_area_m2": wet, "ocean_cells_fed_from_nearest_owned_area_m2": edge}) is None
    assert coverage_refusal({"wet_area_m2": wet, "ocean_cells_fed_from_nearest_owned_area_m2": edge * 1.01})
    assert coverage_refusal({}) is not None          # no wet ocean: nothing to couple


def test_the_coastline_term_is_what_the_spread_moved():
    import math

    import numpy as np

    from woof.hex.ocean_coupled import SPREAD, coastline_terms, own_area_m2

    a = own_area_m2(np.full(10, 3.0, dtype=np.float32), 6.371e6)
    assert a.dtype == np.float64 and abs(a.sum() / (4 * math.pi * 6.371e6 ** 2) - 1) < 1e-15
    # the books are on hex's own areas; the exchange's overlap carried 0.5 % less cooling and 0.5 % more water
    book = {"heat_atm_j": -2.01e18, "water_atm_kg": 3.98e12}
    t = coastline_terms(book, -2.0e18, 4.0e12)
    assert t["heat_atm_exchange_area_j"] == -2.0e18 and t["water_atm_exchange_area_kg"] == 4.0e12
    assert abs(t["coastline_heat_rel"] + 0.005) < 1e-12 and abs(t["coastline_water_rel"] + 0.005) < 1e-12
    assert coastline_terms({"heat_atm_j": 0.0, "water_atm_kg": 0.0}, 0.0, 0.0)["coastline_heat_rel"] == 0.0
    # only the conserved exchanges are spread: a uniform offset of a stress or a cover is a bias everywhere
    assert set(SPREAD) == {"acc_q_sw", "acc_q_ns", "acc_fw"}


def test_the_forecast_door_lists_the_flags():
    from woof.hex.cli import build_parser

    parser = build_parser("forecast")
    sub = next(a for a in parser._actions if getattr(a, "choices", None) and "forecast" in a.choices)
    forecast = sub.choices["forecast"]
    flags = set(forecast._option_string_actions)
    for flag in ("--coupled-ocean-grid", "--coupled-ocean-init", "--coupled-ocean-seconds", "--coupled-ocean-device",
                 "--coupled-ocean-sst-match", "--no-coupled-ocean-sst-match", "--coupled-ocean-books"):
        assert flag in flags, flag
    mode = forecast._option_string_actions["--ocean-mode"]
    assert "coupled" in mode.choices and mode.default is None

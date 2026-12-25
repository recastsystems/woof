"""A regional whole-run row must reach both MPAS gates and the planner."""
import contextlib
import json
import sys
from types import SimpleNamespace

from netCDF4 import Dataset
import pytest

from woof.hex import card_fit, compact_memory, device_admission as da, forecast_door, mesh_ask, mesh_point, numerics
from woof.hex.mpasphys import memory_admission as ma

CARD = da.KNOWN_CARDS["b200"]
LEVELS = 120
SUITE = "convection_permitting"
LES = "config_les_model=prognostic_1.5_order"
CELLS = 450_000
TOTAL = 183_359 * da.MIB
HRRR_CELLS = 936_844
FAILED_CELLS = 1_445_511
RUN_CELLS = 1_379_066
HRRR_LEVELS = 59
LEAN = '92042223781a39c10150cd5fed1d625d78446ce792fd427fa69e0fb2579d359d'
CAPACITY = '3530ea20f9fd2316eed6bcc5adcf39a74576ccc8c3afebd63fc688465a42f72d'
PRODUCTS = '2089e7c81e9346af1c296b4d7b8baf8c1b3457e2c4e98d7de47bbe533c8e728e'


@pytest.fixture
def measured_les(monkeypatch):
    monkeypatch.setattr(numerics, "_mode", "fast")
    # The measured rows are the binary64 lane's; the binary32 default's own price is held in test_fwd_speed_memory_price.
    monkeypatch.setenv("WOOF_HEX_FAST_DEFAULT", "0")
    monkeypatch.setenv("WOOF_HEX_MEMBER_MEMORY", "compact")
    # Fictional points exercise row selection and arithmetic independently of
    # the release measurements.
    monkeypatch.setattr(compact_memory, "measured_rows", lambda: [{
        "route": "mpas", "suite": SUITE, "configuration": "limited-area",
        "levels": LEVELS, "card_sm": 148, "card_threads_per_sm": 2048,
        "card_name_contains": "B200", "physics": [f"dynamics:{LES}"],
        "samples": [{"cells": cells, "peak_bytes": mib * da.MIB}
                    for cells, mib in ((300_000, 50_000), (CELLS, 72_000), (700_000, 110_000))],
        "run_margin_fraction": 0.02, "provenance": "test fixture",
    }])


@pytest.fixture
def door(monkeypatch, tmp_path):
    init = tmp_path / "init.nc"
    with Dataset(init, "w") as ds:
        ds.createDimension("nCells", CELLS)
        ds.createDimension("nVertLevels", LEVELS)
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(cuda=SimpleNamespace(
        Device=lambda device=0: contextlib.nullcontext(), runtime=SimpleNamespace(is_hip=False))))
    monkeypatch.setattr(forecast_door, "read_card_profile", lambda device=0: CARD)
    monkeypatch.setattr(forecast_door, "measure_device_memory", lambda: (TOTAL, TOTAL))
    return SimpleNamespace(init=init, out=tmp_path / "out", lbc_dir=tmp_path / "lbc",
                           mesh="regional", dynamics=[LES], physics_suite=SUITE)


def test_measured_b200_price_matches_forecast_and_plan(measured_les, door):
    expected = 73_440
    first = forecast_door.admit_native_device(door, SimpleNamespace(suite=SUITE))
    second = ma.admit(door)
    card = mesh_point.resolve_card("B200")
    assert card["nameplate_mib"] == 183_359
    options = ma.compact_physics_options(door)
    plan = mesh_point.device_verdict(CELLS, card, levels=LEVELS, suite=SUITE, physics=options)
    assert plan["required_free_mib"] == expected
    assert first.required_bytes == second["required_bytes"][0] == expected * da.MIB
    assert plan["row_measured"] and plan["cells_that_fit"] == 700_000
    assert second["memory_margin"] == 0.02
    assert json.loads((door.out / "device-memory-before-prewarm.json").read_text())["before_kernel_prewarm"]
    assert json.loads((door.out / "device-memory-admission.json").read_text())["required_bytes"]["0"] == expected * da.MIB
    _, _, memory = mesh_ask.price(CELLS, 180, ramp=True, cards=["b200"],
                                  regional_memory={"levels": LEVELS, "suite": SUITE, "physics": options})
    assert memory["b200/convection_permitting"]["cards"]["1"]["required_free_mib"] == expected


def test_options_do_not_borrow_an_unmatched_row(measured_les, door):
    card = mesh_point.resolve_card("b200")
    missing_les = mesh_point.device_verdict(CELLS, card, levels=LEVELS, suite=SUITE)
    different_levels = mesh_point.device_verdict(CELLS, card, levels=55, suite=SUITE)
    assert not missing_les["row_measured"]
    assert not different_levels["row_measured"]
    assert missing_les["required_free_mib"] > different_levels["required_free_mib"]
    door.dynamics.append("config_les_model=3d_smagorinsky")
    assert ma.compact_physics_options(door) is None


def test_refusal_names_the_smallest_change_in_cells(measured_les, door, monkeypatch):
    free = 60_000 * da.MIB
    monkeypatch.setattr(forecast_door, "measure_device_memory", lambda: (free, TOTAL))
    options = ma.compact_physics_options(door)
    plan = mesh_point.device_verdict(CELLS, mesh_point.resolve_card("b200"), budget_mib=60_000,
                                     levels=LEVELS, suite=SUITE, physics=options)
    fitted = plan["cells_that_fit"]
    assert 300_000 < fitted < CELLS
    with pytest.raises(forecast_door.ForecastDoorRefusal, match=f"At 120 levels, up to {fitted:,} cells fit"):
        forecast_door.admit_native_device(door, SimpleNamespace(suite=SUITE))


def test_affine_override_prices_both_native_gates(door):
    door.device_fixed_mib = 5000
    door.device_bytes_per_cell = 160_000
    door.memory_margin = 0.025
    door.headroom_mib = 128
    peak = 5000 * da.MIB + CELLS * 160_000
    required = peak + (peak + 39) // 40 + 128 * da.MIB
    first = forecast_door.admit_native_device(door, SimpleNamespace(suite=SUITE))
    assert first.required_bytes == ma.admit(door)["required_bytes"][0] == required
    assert first.predicted_bytes == peak


def test_b200_startup_sample_cannot_price_a_whole_run():
    observation, = [row for row in card_fit.shipped_observations()
                    if row["id"] == "regional-936844-59l-b200-hrrrv5-startup"]
    assert observation["peak_process_vram_mib"] == 112_286
    assert card_fit.route_floor([observation], 936_844, card="b200", levels=59, route="mpas",
                                suite="hrrrv5", cards=1, base_mib=lambda _: 120_556) is None
    assert observation["id"] not in {row["id"] for row in card_fit.fixed_step_runs([observation])}


def hrrr_shape(door, cells):
    with Dataset(door.init, 'w') as ds:
        ds.createDimension('nCells', cells)
        ds.createDimension('nVertLevels', HRRR_LEVELS)


@pytest.fixture
def hrrr_door(door, monkeypatch):
    monkeypatch.setattr(numerics, "_mode", "fast")
    # The measured rows are the binary64 lane's; the binary32 default's own price is held in test_fwd_speed_memory_price.
    monkeypatch.setenv("WOOF_HEX_FAST_DEFAULT", "0")
    monkeypatch.setenv("WOOF_HEX_MEMBER_MEMORY", "compact")
    monkeypatch.delenv('WOOF_HEX_POOL_RELEASE', raising=False)
    hrrr_shape(door, HRRR_CELLS)
    door.dynamics = []
    door.physics_suite = 'hrrrv5'
    door.streams = door.init.with_suffix('.xml')
    door.streams.write_text(LEAN)
    monkeypatch.setattr(ma, 'file_digest', lambda source, algorithm: SimpleNamespace(
        hexdigest=lambda: source.read().decode()))
    return door


def hrrr_plan(door, cells, *, levels=HRRR_LEVELS, budget_mib=None, run_margin=None):
    return mesh_point.device_verdict(cells, mesh_point.resolve_card('b200'), levels=levels, suite='hrrrv5',
                                     physics=ma.compact_physics_options(door), budget_mib=budget_mib,
                                     run_margin=run_margin)


def test_b200_hrrrv5_prices_measured_and_interpolated_shapes(hrrr_door):
    door = hrrr_door
    first = forecast_door.admit_native_device(door, SimpleNamespace(suite='hrrrv5'))
    assert first.required_bytes == ma.admit(door)['required_bytes'][0]
    plan = hrrr_plan(door, HRRR_CELLS)
    assert first.predicted_bytes == 124_892 * da.MIB
    assert first.required_bytes / da.MIB == pytest.approx(128_014.3, abs=0.001)
    assert plan['required_free_mib'] == 128_014.3 and plan['row_measured']
    assert not plan['pool_pressure']
    assert hrrr_plan(door, HRRR_CELLS + 1)['row_measured']
    assert not hrrr_plan(door, HRRR_CELLS - 1)['row_measured']
    assert not hrrr_plan(door, HRRR_CELLS, levels=120)['row_measured']
    door.streams.write_text('unmeasured-stream-digest')
    custom = forecast_door.admit_native_device(door, SimpleNamespace(suite='hrrrv5'))
    assert custom.required_bytes > first.required_bytes
    assert ma.admit(door)['required_bytes'][0] == custom.required_bytes


def test_b200_failed_capacity_knot_refused_even_at_zero_margin(hrrr_door):
    door = hrrr_door
    door.checkpoint_hours = 10 / 3600
    door.streams.write_text(CAPACITY)
    hrrr_shape(door, FAILED_CELLS)
    with pytest.raises(forecast_door.ForecastDoorRefusal, match=r'keeps 2\.5% over that peak'):
        forecast_door.admit_native_device(door, SimpleNamespace(suite='hrrrv5'))
    door.memory_margin = 0
    plan = hrrr_plan(door, FAILED_CELLS, run_margin=0)
    assert plan['row_measured'] and not plan['fits']
    assert plan['predicted_mib'] == 183_130.2 and plan['required_free_mib'] == 183_386.2
    larger = hrrr_plan(door, FAILED_CELLS + 1, run_margin=0)
    assert larger['row_measured'] and not larger['fits']
    fitted = plan['cells_that_fit']
    speedy = plan['cells_that_run_at_full_speed']
    assert HRRR_CELLS < speedy < fitted < FAILED_CELLS
    with pytest.raises(forecast_door.ForecastDoorRefusal,
                       match=rf'up to {fitted:,} cells fit.*full-speed limit is {speedy:,} cells at 59 levels'):
        forecast_door.admit_native_device(door, SimpleNamespace(suite='hrrrv5'))
    with pytest.raises(ValueError, match=rf'full-speed limit is {speedy:,} cells at 59 levels'):
        ma.admit(door)


def test_b200_pressure_warns_once_and_matches_planner(hrrr_door, monkeypatch, capsys):
    door = hrrr_door
    door.checkpoint_hours = 1
    door.streams.write_text(PRODUCTS)
    hrrr_shape(door, RUN_CELLS)
    free = 190_834_475_008
    monkeypatch.setattr(forecast_door, 'measure_device_memory', lambda: (free, TOTAL))
    plan = hrrr_plan(door, RUN_CELLS, budget_mib=free / da.MIB)
    assert plan['row_measured'] and plan['fits'] and plan['pool_pressure']
    speedy = plan['cells_that_run_at_full_speed']
    assert 1_200_000 < speedy < 1_250_000
    assert not hrrr_plan(door, speedy, budget_mib=free / da.MIB)['pool_pressure']
    assert hrrr_plan(door, speedy + 1, budget_mib=free / da.MIB)['pool_pressure']
    assert forecast_door.admit_native_device(door, SimpleNamespace(suite='hrrrv5')).admitted
    assert ma.admit(door)['cells_that_run_at_full_speed'] == speedy
    log = capsys.readouterr().err
    assert log.count('pool pressure threshold of 10%') == 1
    assert 'every physics boundary' in log
    assert '50.3 million cell-level steps/s versus 55.5 million' in log
    assert 'about 9% lower over 300 steps including history output' in log
    assert f'full-speed limit is {speedy:,} cells at 59 levels' in log
    step, runs, memory = mesh_ask.price(RUN_CELLS, 180, ramp=True, cards=['b200'], budget_mib=free / da.MIB,
        regional_memory={'levels': HRRR_LEVELS, 'suite': 'hrrrv5', 'physics': ma.compact_physics_options(door)})
    assert f'full-speed limit is {speedy:,} cells at 59 levels' in '\n'.join(mesh_ask.price_lines(step, runs, memory))
    door.checkpoint_hours = None
    assert not hrrr_plan(door, RUN_CELLS)['row_measured']


def test_b200_rank_gate_warns_when_free_memory_crosses_pressure_boundary(hrrr_door, monkeypatch, capsys):
    door = hrrr_door
    peak = 124_892 * da.MIB
    required = peak + (peak + 39) // 40
    threshold = (TOTAL + 9) // 10
    readings = iter(((required + threshold, TOTAL), (required + threshold - 1, TOTAL)))
    monkeypatch.setattr(forecast_door, 'measure_device_memory', lambda: next(readings))
    first = forecast_door.admit_native_device(door, SimpleNamespace(suite='hrrrv5'))
    assert first.required_bytes == required
    assert 'WARNING' not in capsys.readouterr().err
    assert ma.admit(door)['pool_pressure']
    assert 'pool pressure threshold of 10%' in capsys.readouterr().err


def test_b200_rank_gate_alone_uses_scoped_fit(hrrr_door):
    door = hrrr_door
    assert ma.admit(door)['required_bytes'][0] / da.MIB == pytest.approx(128_014.3, abs=0.001)

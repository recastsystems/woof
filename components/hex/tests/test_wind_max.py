"""The strongest 10 m wind of every step reaches the history on both physics routes (woof.hex.wind_max).

THE BREAKAGE THIS GUARDS (woof hex 0.7.13): the default MPAS suite and every ArWen-physics suite stored the 10 m wind
of the frame alone, so the strongest-wind maps were top-of-the-hour pictures laid over each other and a squall line that
passed between two hours left nothing on them. CPU tier: a NumPy stand-in for CuPy whose kernel is the CUDA kernel's
loop; tests/test_wind_max_gpu.py launches the kernel itself.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex import wind_max


class _Cp:
    float32 = np.float32
    asarray = staticmethod(np.asarray)
    zeros = staticmethod(np.zeros)
    asnumpy = staticmethod(np.array)
    ascontiguousarray = staticmethod(np.ascontiguousarray)

    class RawKernel:
        def __init__(self, source, name):
            assert name == "hex_wind_max" and "fmaxf" in source

        def __call__(self, grid, block, arguments):
            n, u, v, most = arguments
            assert grid[0] * block[0] >= n
            most[:n] = np.maximum(most[:n], np.sqrt(u[:n] * u[:n] + v[:n] * v[:n]))


def _wind(speed):
    speed = np.asarray(speed, np.float32)
    return speed * np.float32(0.6), speed * np.float32(0.8)


def test_a_gust_front_between_two_hours_is_in_the_next_hours_maximum_and_not_the_one_after():
    wind = wind_max.for_arwen(_Cp(), n_cells=3)
    wind.update(*_wind([5, 5, 5]))
    wind.update(*_wind([5, 30, 5]))          # a squall line crosses the middle cell at 20 past
    wind.update(*_wind([6, 4, 5]))
    half = wind.take(lead_seconds=1800.0)[wind_max.NAME]
    np.testing.assert_allclose(half, [6, 30, 5], rtol=1e-6)
    wind.update(*_wind([7, 4, 5]))
    hour = wind.take(lead_seconds=3600.0)[wind_max.NAME]
    np.testing.assert_allclose(hour, [7, 30, 5], rtol=1e-6)      # a half-hour frame does not start the hour again
    wind.update(*_wind([1, 2, 3]))
    np.testing.assert_allclose(wind.take(lead_seconds=7200.0)[wind_max.NAME], [1, 2, 3], rtol=1e-6)


def test_an_unfinished_hour_goes_on_through_a_checkpoint():
    straight, first, second = (wind_max.for_arwen(_Cp(), n_cells=2) for _ in range(3))
    for wind in (straight, first):
        wind.update(*_wind([20, 3]))
    wind_max.restore_words(second, wind_max.checkpoint_words(first))
    for wind in (straight, second):
        wind.update(*_wind([4, 9]))
    np.testing.assert_array_equal(straight.most, second.most)
    wind_max.restore_words(second, {})       # a checkpoint of an older build: the hour starts at the resume
    with pytest.raises(ValueError):
        wind_max.restore_words(second, {wind_max.CHECKPOINT_KEY: np.zeros(5, np.float32)})


def test_a_fault_leaves_the_field_out_and_never_stops_the_run(capsys):
    wind = wind_max.for_arwen(_Cp(), n_cells=4)
    wind_max.update_from_backend(wind, SimpleNamespace())           # no engine driver
    wind.update(*_wind([1, 1, 1, 1]))
    assert wind.take(lead_seconds=0.0) == {} and "the forecast goes on" in capsys.readouterr().err
    # a partition still hands every rank's fields, so the captures agree
    assert not wind_max.rank_history_arrays({"wind_max": wind}, lead_seconds=0.0)[wind_max.NAME].any()


def _mpas(streams=("u10",), fields=("u10", "v10")):
    start = datetime(2026, 12, 16, 12)
    words = {"u10": np.zeros(5, np.float32), "v10": np.zeros(5, np.float32)}
    layout = SimpleNamespace(fields=[{"pool": "diag_physics", "pool_name": name} for name in fields],
                             dimensions={"nCells": 5, "nCellsSolve": 4})
    diagnostics = SimpleNamespace(cp=_Cp(), session=SimpleNamespace(layout=layout), accumulates=False, when=start,
                                  authority=lambda pool, name: words[name], calls=0)

    def update():
        diagnostics.calls += 1

    diagnostics._update_convective = update
    stream = SimpleNamespace(name="diagnostics", options={"type": "output"})
    output = SimpleNamespace(streams={"diagnostics": stream}, stream_fields=lambda s: list(streams),
                             current_time=lambda step, dt: start, extra_history=lambda: {"other": 1})
    return diagnostics, output, words, start


def test_the_mpas_route_folds_every_step_and_writes_it_beside_the_other_extra_fields():
    diagnostics, output, words, start = _mpas()
    receipt = wind_max.attach_mpas(diagnostics, output)
    assert receipt["enabled"] and diagnostics.accumulates
    for speed in (3, 25, 8):
        words["u10"][:], words["v10"][:] = _wind([speed] * 5)
        diagnostics._update_convective()
    assert diagnostics.calls == 3
    diagnostics.when = start + timedelta(hours=1)
    fields = output.extra_history()
    array, dims, units = fields[wind_max.NAME]
    np.testing.assert_allclose(array, [25, 25, 25, 25, 0], rtol=1e-6)     # the garbage cell is not computed
    assert (dims, units, fields["other"]) == (("nCells",), "m s-1", 1)


def test_a_suite_that_stores_its_own_maximum_keeps_it_and_a_run_without_a_surface_layer_has_none():
    diagnostics, output, _words, _start = _mpas(streams=("u10", wind_max.NAME))
    assert not wind_max.attach_mpas(diagnostics, output)["enabled"]
    diagnostics, output, _words, _start = _mpas(fields=("t2m",))
    assert not wind_max.attach_mpas(diagnostics, output)["enabled"]


def test_the_mpas_layouts_own_field_rows_carry_the_names_the_hook_reads():
    from test_store_history_fields import _layout

    rows = {row["pool_name"] for row in _layout("mesoscale_reference").fields if row["pool"] == "diag_physics"}
    assert {"u10", "v10"} <= rows


@pytest.mark.parametrize("driver", ["run_cuda_v841_forecast.py", "fullstep_lts_forecast_v841.py",
                                    "samehost_rank_group_v841.py", "samehost_forecast_v841.py",
                                    "samehost_restart_v841.py", "fullstep_lts_restart_v841.py"])
def test_every_arwen_executor_arms_folds_and_checkpoints_it(driver):
    source = Path(wind_max.__file__).with_name("drivers").joinpath(driver).read_text(encoding="utf-8")
    assert "wind_max" in source


def test_the_converter_passes_the_maximum_to_the_maps():
    root = Path(__file__).parents[1]
    patch = (root / "engine-patches/converter.patch").read_text(encoding="utf-8")
    assert '+    if mapping.wrf_name == "WSPD10MAX" {' in patch
    assert "+    fn wind_maximum_rides_every_field_set() {" in patch      # run by the recipe with the crate's other tests


def test_a_restart_off_the_hour_keeps_the_forecasts_own_hours():
    """Counted from a restart at 42 minutes no later frame was a whole hour of lead, and the maximum never started again."""
    diagnostics, output, words, resumed = _mpas()
    output.initial_time = resumed - timedelta(minutes=42)
    wind_max.attach_mpas(diagnostics, output)
    seen = []
    for minutes, speed in ((60, 30), (120, 20), (180, 10)):
        words["u10"][:], words["v10"][:] = _wind([speed] * 5)
        diagnostics._update_convective()
        diagnostics.when = output.initial_time + timedelta(minutes=minutes)
        seen.append(float(output.extra_history()[wind_max.NAME][0][0]))
    np.testing.assert_allclose(seen, [30, 20, 10], rtol=1e-6)

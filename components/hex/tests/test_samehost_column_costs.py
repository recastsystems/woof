"""Exercise the TEMPO start-state estimate through the same-host doors."""
import argparse
from pathlib import Path
from types import SimpleNamespace

from netCDF4 import Dataset
import numpy as np
import pytest

from woof.hex.drivers import samehost_column_costs as costs
from woof.hex.drivers import samehost_forecast_v841 as forecast
from woof.hex.drivers import samehost_layouts_v841 as layouts
from woof.hex.regional_door import samehost_argv
from test_build_samehost_layouts_v841 import _grid


def _initial_state(tmp_path):
    grid = _grid(tmp_path)
    order = np.arange(1, 13)
    with Dataset(grid, "a") as mesh:
        mesh.createVariable("indexToCellID", "i4", ("nCells",))[:] = order
    init = tmp_path / "init.nc"
    with Dataset(init, "w") as state:
        state.createDimension("Time", 2)
        state.createDimension("nCells", len(order))
        state.createDimension("nVertLevels", 2)
        state.createVariable("indexToCellID", "i4", ("nCells",))[:] = order
        cell_level = ("Time", "nCells", "nVertLevels")
        level_cell = ("nVertLevels", "nCells")
        state.createVariable("pressure", "f4", cell_level)[:] = 100_000
        theta = state.createVariable("theta", "f4", cell_level)
        theta[:] = 280
        theta[0, 2, :] = 250
        qv = state.createVariable("qv", "f4", cell_level)
        qv[:] = 0.0
        qv[0, 2, 0] = 5.2e-4  # Supersaturated over ice at 250 K, but not over liquid.
        qv[1, :, :] = 0.03    # Only the first record should be used.
        qr = state.createVariable("qr", "f4", level_cell)
        qr[:] = 0.0
        qr[0, 0] = 2e-5       # With condensate, the first level activates the entire column.
        qr[1, 1] = 1e-13      # Below the cutoff.
    return grid, init


def test_tempo_costs_use_condensate_and_ice_supersaturation(tmp_path):
    grid, init = _initial_state(tmp_path)
    work = costs.tempo_start_costs(grid, init)
    assert work.tolist() == [11, 2, 10] + [2] * 9


def test_tempo_costs_refuse_reordered_or_missing_state(tmp_path):
    grid, init = _initial_state(tmp_path)
    with Dataset(init, "a") as state:
        state["indexToCellID"][:] = np.arange(12, 0, -1)
    with pytest.raises(ValueError, match="identical indexToCellID"):
        costs.tempo_start_costs(grid, init)
    with Dataset(init, "a") as state:
        state["indexToCellID"][:] = np.arange(1, 13)
        state["qv"][0, 1, 0] = np.nan
    with pytest.raises(ValueError, match="finite qv"):
        costs.tempo_start_costs(grid, init)


def test_tempo_costs_cache_binds_to_init_bytes(tmp_path, monkeypatch):
    grid, init = _initial_state(tmp_path)
    root = tmp_path / "out"
    first = costs.cached_tempo_start_costs(grid, init, root)
    with monkeypatch.context() as warm:
        warm.setattr(costs, "tempo_start_costs", lambda *args: pytest.fail("warm cache read the init"))
        assert costs.cached_tempo_start_costs(grid, init, root) == first
    with Dataset(init, "a") as state:
        state["qv"][0, 3, 1] = 0.03
    second = costs.cached_tempo_start_costs(grid, init, root)
    assert second != first
    assert np.load(second)[3] == 10
    assert np.load(first)[3] == 2


@pytest.mark.parametrize("init_on_request", [True, False], ids=["fork-request", "mpas-admission"])
def test_tempo_cut_is_wired_to_forecast_and_regional_options(tmp_path, monkeypatch, init_on_request):
    grid, init = _initial_state(tmp_path)
    monkeypatch.setenv("WOOF_HEX_CACHE_ROOT", str(tmp_path / "cache"))
    parser = argparse.ArgumentParser()
    forecast.add_partition_arguments(parser)
    flags = ["--samehost-partition", "balanced-halo", "--samehost-column-cost-model", "tempo-start"]
    arguments = parser.parse_args(flags)
    assert samehost_argv(arguments) == flags
    request = SimpleNamespace(grid=grid)
    if init_on_request:
        request.init = init
    else:
        arguments.init = init

    def build(grid_path, **kwargs):
        assert grid_path == grid
        assert kwargs["ranks"] == 2
        assert kwargs["partition_method"] == "balanced-halo"
        assert kwargs["column_cost_model"] == "tempo-start"
        assert kwargs["init"] == init
        return {"part": "example.part.2", "layouts": "example.npz"}

    monkeypatch.setattr(layouts, "build_assets", build)
    arguments.samehost_devices = "0,1"
    forecast.validate_partition_options(arguments)
    selected = forecast.built_layout_arguments(arguments, request, 2)
    assert selected.samehost_part == Path("example.part.2")
    with pytest.raises(ValueError, match="choose one"):
        forecast.validate_partition_options(SimpleNamespace(**vars(arguments) | {"samehost_column_costs": Path("work.npy")}))
    with pytest.raises(ValueError, match="needs --samehost-partition"):
        forecast.validate_partition_options(parser.parse_args(flags[2:]))


def test_tempo_builder_passes_weights_and_leaves_default_assets_intact(tmp_path, monkeypatch):
    grid, init = _initial_state(tmp_path)
    calls = []

    def metis(executable, graph, ranks, log, *, objective, seed=841, balance_per_mille=None):
        calls.append((graph.read_text().splitlines()[0], balance_per_mille))
        part = Path(f"{graph}.part.{ranks}")
        part.write_text("0\n" * 6 + "1\n" * 6)
        log.write_text(objective)
        return [executable], part

    monkeypatch.setattr(layouts, "metis_program", lambda _: "gpmetis")
    monkeypatch.setattr(layouts, "_metis_run", metis)
    args = dict(ranks=2, output_dir=tmp_path / "out")
    default = layouts.build_assets(grid, **args)
    weighted = layouts.build_assets(grid, **args, partition_method="balanced-halo",
                                    column_cost_model="tempo-start", init=init)
    assert calls == [("12 11", None)] * 2 + [("12 11 010 2", 29)] * 4
    assert weighted["column_cost_model"] == "tempo-start"
    assert weighted["partition_choice"]["constraints"] == ["cells", "column_cost"]
    assert default["layouts"] != weighted["layouts"]
    assert layouts.build_assets(grid, **args) == default

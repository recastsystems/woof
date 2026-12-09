"""The same-host driver hands every gfs_v17 rank the whole mesh's set-up values (samehost_forecast_v841).

What this prevents: each rank's gfs_v17 host formed the drag's vertical coordinate from its own columns, so a
multi-rank gfs_v17 forecast was not the one-card forecast. The driver gathers the owned columns of the step-1
interface pressure into one-card order and registers them (and the mesh's cell areas) on every rank; a resumed run
registers the areas only; another suite registers nothing.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import test_samehost_identity_v841 as base
from woof.hex.drivers import samehost_forecast_v841 as driver
from woof.hex.drivers.samehost_forecast_v841 import _gfs_v17_whole_mesh, _whole_mesh_cell_area
from woof.hex.host_lifetime import release_preparation


class _Group:
    def __init__(self, layouts, whole, gfs=True):
        self.layouts, self.whole, self.gfs, self.calls = layouts, whole, gfs, []

    def call(self, name, **kwargs):
        self.calls.append((name, kwargs))
        if name == "gfs_v17_interface_pressure":
            if not self.gfs:
                return [None] * len(self.layouts)
            if not kwargs["columns"]:
                return [{"pressure": None}] * len(self.layouts)
            return [{"pressure": self.whole[:, lay.cell_l2g[: lay.n_owned_cells]]} for lay in self.layouts]
        return [None] * len(self.layouts)


def _host():
    mesh = SimpleNamespace(arrays={"areaCell": np.arange(1.0, 13.0)})
    return {"prepared": SimpleNamespace(mesh=mesh)}


def _mesh_value(mesh, name):
    if name not in mesh.arrays:
        raise AttributeError(f"mesh has no {name!r}")
    return mesh.arrays[name]


_PROOF = SimpleNamespace(_mesh_value=_mesh_value)


def _area(layouts):
    """The areas as the driver takes them: from the prepared mesh, before the preparation is released."""
    host = _host()
    area = _whole_mesh_cell_area(host["prepared"].mesh, _PROOF, layouts)
    release_preparation(host)
    assert not hasattr(host["prepared"], "mesh")        # what the step scope finds
    return area


@pytest.mark.parametrize("n_ranks", [2, 3, 4])
def test_whole_interface_pressure_is_the_one_card_array(n_ranks):
    layouts = base._layouts(n_ranks)
    whole = np.arange(5 * 12, dtype=np.float32).reshape(5, 12) * np.float32(1.5)
    group = _Group(layouts, whole)
    receipt = _gfs_v17_whole_mesh(group, layouts, _area(layouts), first_step=True)
    name, kwargs = group.calls[-1]
    assert name == "gfs_v17_whole_mesh"
    assert kwargs["interface_pressure"].tobytes() == whole.tobytes()
    assert np.array_equal(kwargs["cell_area"], np.arange(1.0, 13.0))
    assert receipt == {"interface_pressure": [5, 12], "cell_area": 12}


def test_a_resumed_run_registers_the_areas_only():
    layouts = base._layouts(2)
    group = _Group(layouts, None)
    _gfs_v17_whole_mesh(group, layouts, _area(layouts), first_step=False)
    name, kwargs = group.calls[-1]
    assert name == "gfs_v17_whole_mesh" and kwargs["interface_pressure"] is None
    assert group.calls[0] == ("gfs_v17_interface_pressure", {"columns": False})


def test_another_suite_registers_nothing():
    layouts = base._layouts(2)
    group = _Group(layouts, None, gfs=False)
    assert _gfs_v17_whole_mesh(group, layouts, _area(layouts), first_step=True) is None
    assert [name for name, _ in group.calls] == ["gfs_v17_interface_pressure"]


def test_the_areas_are_taken_before_the_preparation_is_released():
    """THE BREAKAGE THIS PREVENTS (two ranks at 60 km, 1 Dec 2026): the areas were read from host["prepared"].mesh
    inside the step scope, after release_preparation had dropped the mesh, and every gfs_v17 run on more than one rank
    stopped before step 1. The driver takes them first, as a copy of its own, and hands the array in."""
    import inspect

    source = inspect.getsource(driver._execute_samehost)
    take = source.index("_whole_mesh_cell_area(")
    release = source.index('local_call("release_preparation")')
    use = source.index("_gfs_v17_whole_mesh(group")
    assert take < release < use
    assert 'host["prepared"]' not in inspect.getsource(_gfs_v17_whole_mesh)
    layouts = base._layouts(2)
    host = _host()
    area = _whole_mesh_cell_area(host["prepared"].mesh, _PROOF, layouts)
    host["prepared"].mesh.arrays["areaCell"][:] = -1.0     # the array is the driver's own copy
    release_preparation(host)
    whole = np.ones((5, 12), dtype=np.float32)
    group = _Group(layouts, whole)
    _gfs_v17_whole_mesh(group, layouts, area, first_step=True)
    assert np.array_equal(group.calls[-1][1]["cell_area"], np.arange(1.0, 13.0))


def test_one_rank_takes_nothing_and_a_mesh_without_areas_stops_gfs_v17_only_by_name():
    assert _whole_mesh_cell_area(_host()["prepared"].mesh, _PROOF, base._layouts(1)) is None
    bare = SimpleNamespace(arrays={})
    layouts = base._layouts(2)
    assert _whole_mesh_cell_area(bare, _PROOF, layouts) is None
    other = _Group(layouts, None, gfs=False)
    assert _gfs_v17_whole_mesh(other, layouts, None, first_step=True) is None      # another suite: nothing asked
    with pytest.raises(RuntimeError, match="areaCell"):
        _gfs_v17_whole_mesh(_Group(layouts, np.ones((5, 12), dtype=np.float32)), layouts, None, first_step=True)


def test_a_limited_area_gfs_v17_run_on_ranks_runs_with_one_line(capsys):
    """0.7.3: it runs (it was refused); the line says the coordinate leaves out the one-card garbage column."""
    layouts = base._layouts(2)
    group = _Group(layouts, np.zeros((5, 12), dtype=np.float32))
    _gfs_v17_whole_mesh(group, layouts, np.arange(1.0, 13.0), first_step=True, regional=True)
    assert [name for name, _ in group.calls] == ["gfs_v17_interface_pressure", "gfs_v17_whole_mesh"]
    assert "garbage column" in capsys.readouterr().out


def test_a_limited_area_run_of_another_suite_is_untouched():
    layouts = base._layouts(2)
    group = _Group(layouts, None, gfs=False)
    assert _gfs_v17_whole_mesh(group, layouts, np.arange(1.0, 13.0), first_step=True, regional=True) is None


def test_the_driver_binds_every_name_it_reads_for_the_areas():
    """THE BREAKAGE THIS PREVENTS: a read of the areas written straight into the driver used numpy under a name the
    driver function never binds, which would have stopped every run on more than one rank, of any suite, at set-up.
    The driver function names numpy nowhere; the reader imports it itself."""
    import ast
    import inspect

    module = ast.parse(inspect.getsource(driver))
    bound = {alias.asname or alias.name for node in module.body if isinstance(node, (ast.Import, ast.ImportFrom))
             for alias in node.names}
    function = next(node for node in module.body
                    if isinstance(node, ast.FunctionDef) and node.name == "_execute_samehost")
    local = {alias.asname or alias.name for node in ast.walk(function)
             if isinstance(node, (ast.Import, ast.ImportFrom)) for alias in node.names}
    used = {node.id for node in ast.walk(function) if isinstance(node, ast.Name) and node.id in ("np", "numpy")}
    assert used <= bound | local


def test_a_run_on_ranks_says_whether_it_writes_the_gfs_format_files():
    """THE BREAKAGE THIS PREVENTS: a gfs_v17 run on several ranks wrote its model history and no gfs-sfcf file, and
    nothing in its output said so.  The ranks now write them (gfs_history.rank_take, gathered by the coordinator); the
    run's line says which, right where the ranks are known to run gfs_v17."""
    import inspect

    assert driver.GFS_HISTORY_ON_RANKS.startswith("written") and "gfs-sfcf" in driver.GFS_HISTORY_ON_RANKS
    assert driver.GFS_HISTORY_OFF_ON_RANKS.startswith("not written")
    source = inspect.getsource(driver._execute_samehost)
    call = source.index("gfs_ranks = _gfs_v17_whole_mesh(")
    said = source.index('"gfs_history_files": gfs_ranks_status')
    assert call < said < call + 900
    # the status names what happened: written (every rank armed), off, or armed on some ranks only
    assert source.index("gfs_ranks_status = GFS_HISTORY_OFF_ON_RANKS") < source.index(
        "gfs_ranks_status = GFS_HISTORY_ON_RANKS") < call
    assert "GFS_HISTORY_PARTIAL_ON_RANKS.format(armed=armed)" in source
    assert driver.GFS_HISTORY_PARTIAL_ON_RANKS.startswith("not written")
    assert "if gfs_ranks is not None:" in source[call:said]
    assert source.index('group.call("gfs_geometry")') < call
    assert 'group.call("gfs_take", step=step)' in source

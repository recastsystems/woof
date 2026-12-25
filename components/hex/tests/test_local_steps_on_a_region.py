"""--fullstep-local-timestep on a region: its outermost edges have one cell, and a restart on an analysis goes on.

THE BREAKAGES THESE PREVENT (to 0.7.15): the observer mode refused every region ("invalid closed-mesh edge geometry");
--skeb read the wind's loss at the outermost edges, where a region has no density, and one such word made every wind
not-a-number; a restart on an analysis stopped on a missing argument."""
import ast
import inspect
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from woof.hex.fullstep_lts import buffer_rates, geometric_rates

#: Six cells in a row, fine at the left end; the first and the last edge are the region's outermost (-1: no cell).
ENDS = np.array([[0, -1], [0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, -1]])
LENGTHS = np.array([3e3, 3e3, 3e3, 6e3, 12e3, 12e3, 12e3])


def test_a_regions_outer_edges_count_for_their_one_cell():
    assert geometric_rates(LENGTHS, ENDS, 6, 8).tolist() == [1, 1, 1, 2, 4, 4]
    # a closed ring of the same cells keeps the rates it had
    ring = np.array([[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 0]])
    assert geometric_rates(np.array([3e3, 3e3, 6e3, 12e3, 12e3, 3e3]), ring, 6, 8).tolist() == [1, 1, 1, 2, 4, 1]


def test_the_two_ring_margin_reads_no_cell_behind_the_outer_edge():
    # -1 read as an index is the LAST cell: the coarse right end would take the fine left end's rate
    assert buffer_rates([1, 1, 4, 4, 4, 4], ENDS).tolist() == [1, 1, 1, 1, 4, 4]


@pytest.mark.parametrize("ends, lengths", [([[0, 6]], [3e3]), ([[-1, -1]], [3e3]), ([[0, -2]], [3e3]), ([[0, 1]], [0.0])])
def test_an_edge_that_is_none_is_still_refused(ends, lengths):
    with pytest.raises(ValueError, match="invalid edge geometry"):
        geometric_rates(np.array(lengths), np.array(ends), 6, 8)


def test_the_observer_reads_a_regions_own_mesh():
    pytest.importorskip("cupy")
    from woof.hex.cuda_fullstep_lts_shadow import observed_mesh

    base = NS(arrays={"dcEdge": LENGTHS, "cellsOnEdge": ENDS})
    driver = NS(ncells=7, regional_v841=NS(padded=NS(base=base), n_cells_solve=6))   # the card's arrays hold one more
    assert geometric_rates(*observed_mesh(driver), 8).tolist() == [1, 1, 1, 2, 4, 4]


@pytest.mark.parametrize("density", [np.nan, 0.0])
def test_the_outermost_edge_does_not_feed_the_backscatter(monkeypatch, density):
    from test_lts_stochastic import runtime

    forcing = runtime(monkeypatch)
    forcing.resource.edge_interior = np.array([1, 1, 0], np.float32)       # edge 2 is the region's outermost
    momentum = np.full((2, 3), -2, np.float32)
    dense = np.ones((2, 3), np.float32)
    dense[:, 0] = density                                                  # class 0 holds edge 2 as its first
    forcing.begin_macro(0, 4)
    forcing.apply(0, NS(rho_theta=np.ones((2, 2), np.float32), rho_u=momentum), state=NS(rho=np.ones((2, 2), np.float32)),
                  rho_edge=dense, normal_velocity=np.ones((2, 3), np.float32), time_seconds=0, dt=1, names=())
    assert forcing.sink_integral.tolist() == [[2, 0, 0]] * 2


def test_the_restart_on_an_analysis_names_every_argument():
    from woof.hex import jedi_contract
    from woof.hex.drivers import fullstep_lts_forecast_v841 as local

    calls = [node for node in ast.walk(ast.parse(Path(local.__file__).read_text()))
             if isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "recouple_da_cycling"]
    assert calls
    for call in calls:
        inspect.signature(jedi_contract.recouple_da_cycling).bind(*call.args, **{k.arg: None for k in call.keywords})

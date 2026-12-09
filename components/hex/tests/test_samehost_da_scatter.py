"""A DA-cycling restart (``--da-analysis``) on the WOOF-ArWen route's same-host ranks starts every rank from the analysis.

THE BREAKAGE THIS PREVENTS: before 0.7.6 the ranks refused the restart (they never cut the recoupled analysis to their
columns and halos), so an analysis-started forecast on a mesh one card does not hold could not run at all. The
analysis is now cut to every rank's local columns and edges, halos included, and replaces the dycore state and saved
diagnostics only; the physics backend, the pending GF dynamics tendencies, the stochastic pattern and the GFS-format
stream resume from the checkpoint, as on one card (run_cuda_v841_forecast) and in the one-card LTS restart.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex.driver import DrySavedDiagnostics
from woof.hex.drivers import samehost_restart_v841 as restart
from woof.hex.drivers.fullstep_lts_restart_v841 import _SAVED
from woof.hex.state import PrognosticState

LEVELS, CELLS, EDGES, SPECIES = 4, 10, 17, 3
EDGE_FIELDS = ("rho_u", "normal_velocity")


def _analysis(seed=3):
    rng = np.random.default_rng(seed)
    state = PrognosticState(rho=rng.random((LEVELS, CELLS)), rho_theta=rng.random((LEVELS, CELLS)),
                            rho_u=rng.random((LEVELS, EDGES)), rho_w=rng.random((LEVELS + 1, CELLS)),
                            scalars=rng.random((SPECIES, LEVELS, CELLS)), time_seconds=3600.0)
    shape = {"vertical_velocity": (LEVELS + 1, CELLS)}
    saved = DrySavedDiagnostics(**{name: rng.random(shape.get(name, (LEVELS, EDGES if name in EDGE_FIELDS
                                                                       else CELLS))) for name in _SAVED})
    return state, saved


def _layouts():
    # Two ranks with one halo ring each: owned cells first, then halo cells owned by the other rank.
    return [SimpleNamespace(cell_l2g=np.array([0, 1, 2, 3, 4, 5, 6]), edge_l2g=np.arange(0, 11),
                            n_owned_cells=5, n_owned_edges=9),
            SimpleNamespace(cell_l2g=np.array([5, 6, 7, 8, 9, 3, 4]), edge_l2g=np.r_[9:17, 6:9],
                            n_owned_cells=5, n_owned_edges=8)]


def _written_entry(layout, marker):
    cells, edges = len(layout.cell_l2g), len(layout.edge_l2g)
    f32 = np.float32
    state = {"time_seconds": 3600.0, "rho": np.full((LEVELS, cells), -1, f32),
             "rho_theta": np.full((LEVELS, cells), -1, f32), "rho_u": np.full((LEVELS, edges), -1, f32),
             "rho_w": np.full((LEVELS + 1, cells), -1, f32), "scalars": np.full((SPECIES, LEVELS, cells), -1, f32)}
    state["saved"] = {name: np.full(((LEVELS + 1) if name == "vertical_velocity" else LEVELS,
                                     edges if name in EDGE_FIELDS else cells), -1, f32) for name in _SAVED}
    return {"state": state, "backend_state": {"accumulators": marker}, "forcing": {"rthdynten": marker},
            "stochastic": {"pattern": marker}, "gfs_history": {"running": marker}}


def _checkpoint(layouts):
    return {"ranks": [_written_entry(layout, object()) for layout in layouts], "step": 12,
            "valid_time": "2026-12-08_01:00:00"}


def test_every_rank_starts_from_the_analysis_on_its_columns_and_halos():
    layouts = _layouts()
    state, saved = _analysis()
    checkpoint = _checkpoint(layouts)
    kept = [{key: entry[key] for key in entry if key != "state"} for entry in checkpoint["ranks"]]
    restart.scatter_analysis(checkpoint, layouts, state, saved)
    for entry, layout, before in zip(checkpoint["ranks"], layouts, kept):
        cells, edges = layout.cell_l2g, layout.edge_l2g
        local = entry["state"]
        assert local["time_seconds"] == 3600.0
        for name in ("rho", "rho_theta", "rho_w", "scalars"):
            np.testing.assert_array_equal(local[name], getattr(state, name)[..., cells].astype(np.float32))
            assert local[name].dtype == np.float32 and local[name].flags.c_contiguous
        np.testing.assert_array_equal(local["rho_u"], state.rho_u[..., edges].astype(np.float32))
        for name in _SAVED:
            index = edges if name in EDGE_FIELDS else cells
            np.testing.assert_array_equal(local["saved"][name], getattr(saved, name)[..., index].astype(np.float32))
        # The physics resumes from the checkpoint, as on one card: the same objects, untouched.
        for key, value in before.items():
            assert entry[key] is value


def test_the_ranks_owned_columns_reassemble_the_whole_analysis():
    layouts = _layouts()
    state, saved = _analysis(seed=11)
    checkpoint = restart.scatter_analysis(_checkpoint(layouts), layouts, state, saved)
    whole = np.full((LEVELS, CELLS), np.nan, np.float32)
    whole_u = np.full((LEVELS, EDGES), np.nan, np.float32)
    for entry, layout in zip(checkpoint["ranks"], layouts):
        whole[:, layout.cell_l2g[:layout.n_owned_cells]] = entry["state"]["rho_theta"][:, :layout.n_owned_cells]
        whole_u[:, layout.edge_l2g[:layout.n_owned_edges]] = entry["state"]["rho_u"][:, :layout.n_owned_edges]
    np.testing.assert_array_equal(whole, state.rho_theta.astype(np.float32))
    np.testing.assert_array_equal(whole_u, state.rho_u.astype(np.float32))


def test_the_resumed_constructor_reads_the_analysis():
    layouts = _layouts()
    state, saved = _analysis(seed=5)
    checkpoint = restart.scatter_analysis(_checkpoint(layouts), layouts, state, saved)
    kwargs = restart.constructor_kwargs(checkpoint["ranks"][1])
    np.testing.assert_array_equal(kwargs["state"].rho, state.rho[:, layouts[1].cell_l2g].astype(np.float32))
    np.testing.assert_array_equal(kwargs["saved_diagnostics"].exner,
                                  saved.exner[:, layouts[1].cell_l2g].astype(np.float32))
    assert kwargs["backend_restart"] is checkpoint["ranks"][1]["backend_state"]
    assert kwargs["state"].time_seconds == 3600.0


def test_a_partition_of_another_rank_count_is_refused():
    layouts = _layouts()
    state, saved = _analysis()
    with pytest.raises(ValueError, match="2 ranks and the partition 1"):
        restart.scatter_analysis(_checkpoint(layouts), layouts[:1], state, saved)


def test_an_analysis_on_other_rank_columns_is_refused():
    layouts = _layouts()
    state, saved = _analysis()
    checkpoint = _checkpoint(layouts)
    shorter = [SimpleNamespace(**vars(layouts[0])), layouts[1]]
    shorter[0].cell_l2g = layouts[0].cell_l2g[:-1]
    with pytest.raises(ValueError, match="resume misaligned"):
        restart.scatter_analysis(checkpoint, shorter, state, saved)

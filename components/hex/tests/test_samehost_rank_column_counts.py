"""A rank's own column count in its physics state is assembled with the columns it counts.

What this prevents: the gfs_v17 host's checkpoint state (``woof.core.gfs_v17_host`` / ``gfs_v17_pool_f32``
export_state) carries its column count and the pool's CCPP horizontal extents, which are each rank's local column
count. The boundary assembly required every rank's scalars equal, so every gfs_v17 forecast on more than one rank
stopped at its end-of-run boundary ("rank 1: backend scalar metadata differs at 'seam/scalars/gfs_v17_host/ncol'")
after writing its history. The assembled record must be the one card's record, word for word.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import test_samehost_identity_v841 as base
from compare_2gpu_invariance_v841 import compare_boundary_records
from woof.hex.cuda_dualrun import fingerprint_atmosphere
from woof.hex.drivers.samehost_identity_v841 import collect_owned, reconstruct_boundary
from woof.hex.partition_executor_v841 import ExecutorError

_COUNTS = ("horizontal_dimension", "horizontal_loop_extent",
           "number_of_points_in_x_direction_for_this_MPI_rank", "number_of_x_points_for_current_cubed_sphere_tile")


def _host_state(columns, cells):
    """The shape of the gfs_v17 host's export_state for the columns ``cells`` of a 12-cell mesh."""
    return {
        "schema": "gpuwm.gfs_v17_host/v1", "ncol": int(columns), "nlev": 4, "dt": 720.0, "kdt": 5,
        "radiation_ran": True, "olr": np.linspace(200.0, 300.0, 12)[cells], "views": ["specific_humidity"],
        "scalars": {**{name: int(columns) for name in _COUNTS}, "vertical_layer_dimension": 4,
                    "timestep_for_physics": 720.0},
        "arrays": {"soil": np.arange(48, dtype=np.float64).reshape(4, 12)[:, cells],
                   "column_level": np.arange(204, dtype=np.float32).reshape(12, 17)[cells, :],
                   "table": np.arange(17.0)},
    }


def _backend(columns, cells, backend):
    return {"soil": backend["soil"][cells, :], "edge": backend["edge"],
            "schema": backend["schema"], "step": backend["step"],
            "seam": {"scalars": {"gfs_v17_host": _host_state(columns, cells)}}}


def _collections(layouts, mutate=None):
    atmosphere, backend = base._truth()
    collections = []
    for rank, layout in enumerate(layouts):
        local_state = SimpleNamespace(time_seconds=120.0)
        local_saved = SimpleNamespace()
        for name, owner, kind in base.legacy._ATMO_FIELDS:
            value = getattr(getattr(atmosphere, owner), name)[..., getattr(layout, f"{kind}_l2g")].copy()
            value[..., getattr(layout, f"n_owned_{kind}s"):] = np.float32(-42)
            setattr(local_state if owner == "state" else local_saved, name, value)
        local = _backend(layout.n_local_cells, layout.cell_l2g, backend)
        local["edge"] = backend["edge"][..., layout.edge_l2g]
        if mutate is not None:
            mutate(rank, layout, local)
        stack = {
            "driver": SimpleNamespace(atmosphere=SimpleNamespace(state=local_state, saved=local_saved)),
            "backend": SimpleNamespace(restart_state=lambda payload=local: payload),
        }
        collections.append(collect_owned(layouts, rank, stack))
    one_card = _backend(12, np.arange(12), backend)
    reference = {"atmosphere": fingerprint_atmosphere(atmosphere),
                 "backend": base.legacy.proof.fingerprint_nested_arrays(one_card)}
    return collections, reference


@pytest.mark.parametrize("streamed", ["1", "0"])
@pytest.mark.parametrize("n_ranks", [1, 2, 3, 4])
def test_rank_column_counts_assemble_to_the_one_card_record(n_ranks, streamed, monkeypatch):
    monkeypatch.setenv("WOOF_HEX_BOUNDARY_STREAMED", streamed)
    layouts = base._layouts(n_ranks)
    collected, reference = _collections(layouts)
    record = reconstruct_boundary(layouts, collected, proof=base.legacy.proof)
    assert record["atmosphere"] == reference["atmosphere"]
    assert record["backend"] == reference["backend"]
    assert "rank_metadata_divergences" not in record
    outcome = compare_boundary_records(record, reference)
    assert outcome["state_invariant"] and outcome["metadata_diffs"] == []
    assert record["backend"]["scalars"]["seam/scalars/gfs_v17_host/ncol"] == 12


@pytest.mark.parametrize("leaf", ["ncol", "scalars/horizontal_loop_extent"])
def test_a_count_that_is_not_the_ranks_local_columns_is_named(leaf):
    layouts = base._layouts(2)

    def owned_only(rank, layout, local):
        if rank == 1:
            host = local["seam"]["scalars"]["gfs_v17_host"]
            if leaf == "ncol":
                host["ncol"] = layout.n_owned_cells
            else:
                host["scalars"]["horizontal_loop_extent"] = layout.n_owned_cells
    collected, _ = _collections(layouts, owned_only)
    with pytest.raises(ExecutorError, match=f"rank 1: 'seam/scalars/gfs_v17_host/{leaf}' is 6, not the rank's 8 local"):
        reconstruct_boundary(layouts, collected, proof=base.legacy.proof)


def test_other_rank_scalars_that_differ_still_stop_the_boundary():
    layouts = base._layouts(2)

    def clock(rank, layout, local):
        if rank == 1:
            local["seam"]["scalars"]["gfs_v17_host"]["kdt"] = 6
    collected, _ = _collections(layouts, clock)
    with pytest.raises(ExecutorError, match="backend scalar metadata differs at 'seam/scalars/gfs_v17_host/kdt'"):
        reconstruct_boundary(layouts, collected, proof=base.legacy.proof)

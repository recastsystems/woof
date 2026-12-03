"""The boundary assembly and the engine name the same per-rank leaves of the gfs_v17 host state.

What this prevents: the engine's gfs_v17 host holds counts of its own columns in its checkpoint state, and the
boundary assembly must know each of them by path (``samehost_identity_v841._RANK_COLUMN_COUNTS``); any other
scalar that differs between ranks stops the run at its next boundary record, after the forecast was written
("rank 1: backend scalar metadata differs at 'seam/scalars/gfs_v17_host/ncol'", two cards at 30 km, 1 Dec 2026).
The engine declares the class of every leaf of that state (``woof.core.gfs_v17_rank_state``) and its own test
fails when the host sets a column count it does not list. These tests fail when the two lists part, and when the
assembly walks the state to other paths than the ones the engine classes.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from woof.core import gfs_v17_rank_state as rank_state
from woof.hex.drivers import samehost_identity_v841 as identity

_SEAM = "seam/scalars/gfs_v17_host/"


def _payload(columns, levels=5):
    """A payload of the host's shape for ``columns`` columns, from the engine's pool template (no card)."""
    template = json.loads((rank_state.DATA / "gfs_v17_pool_template.json").read_text())
    dims = dict(template["dims"], col=columns, lev=levels, levi=levels + 1)
    scalars = dict(template["scalars"])
    for path in rank_state.RANK_COLUMN_COUNTS:
        if "/" in path:
            scalars[path.split("/", 1)[1]] = columns
    arrays = {name: np.zeros(tuple(dims[d] for d in names), dtype=np.int32 if dtype.startswith("int") else np.float64)
              for name, (names, dtype) in template["arrays"].items()}
    return {"schema": "gpuwm.gfs_v17_host/v1", "ncol": columns, "nlev": levels, "dt": 360.0, "kdt": 3,
            "radiation_ran": True, "olr": np.zeros(columns), "views": ["specific_humidity", "x_wind_at_10m"],
            "scalars": scalars, "arrays": arrays}


def test_the_assembly_and_the_engine_list_the_same_column_counts():
    assert set(identity._RANK_COLUMN_COUNTS) == {_SEAM + path for path in rank_state.RANK_COLUMN_COUNTS}
    assert len(identity._RANK_COLUMN_COUNTS) == len(rank_state.RANK_COLUMN_COUNTS) == 5


def test_the_assembly_walks_the_state_to_the_paths_the_engine_classes():
    payload = _payload(40_962)
    arrays, scalars = {}, {}
    identity._walk_leaves("", {"seam": {"scalars": {"gfs_v17_host": payload}}}, arrays, scalars)
    walked = {path[len(_SEAM):] for path in (*arrays, *scalars)}
    assert walked == set(rank_state.walk(payload))
    classes = {path: rank_state.leaf_class(path, {**arrays, **scalars}[_SEAM + path], 40_962) for path in walked}
    assert None not in classes.values()
    # what differs between ranks by construction is exactly what the assembly names
    assert {_SEAM + path for path, kind in classes.items() if kind == rank_state.RANK_COUNT} \
        == set(identity._RANK_COLUMN_COUNTS)
    # everything else the assembly compares as a scalar is a setting, a clock value or the schema
    for path in scalars:
        kind = classes[path[len(_SEAM):]]
        assert kind in (rank_state.RANK_COUNT, rank_state.SETTING, rank_state.CLOCK, rank_state.STRUCTURE), path


@pytest.mark.parametrize("columns", [40_962, 163_842, 327_681, 444_566])
def test_no_leaf_without_a_column_axis_can_be_taken_for_a_column_array(columns):
    """The assembly classes an array by its extents (``classify_partition_axis``): at working sizes no setting or
    table of the pool has an extent of a rank's cells, edges or vertices, at 55 or at 127 levels."""
    from woof.hex.partition_executor_v841 import classify_partition_axis
    for levels in (55, 127):
        payload = _payload(columns, levels)
        for name, value in payload["arrays"].items():
            kind, _axis = classify_partition_axis(value.shape, n_local_cells=columns, n_local_edges=3 * columns - 6,
                                                  n_local_vertices=2 * columns - 4)
            declared = rank_state.leaf_class(f"arrays/{name}", value, columns)
            assert (kind == "cell") == (declared == rank_state.COLUMNS), (name, value.shape, kind, declared)

"""A checkpoint of the default global physics resumes on another number of cards. To 0.7.13 it held each card's own columns
and nothing said which they were, so a run stopped on two cards could go on only on two."""
import pickle
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex import forecast_door as fd, restart_ranks, restart_resplit as rs
from woof.hex.drivers import samehost_forecast_v841 as samehost, samehost_restart_v841 as restart
from woof.hex.drivers.fullstep_lts_restart_v841 import _EDGE_FIELDS, _SAVED
from woof.hex.drivers.run_cuda_v841_forecast import CHECKPOINT_SCHEMA

CELLS, EDGES, LEVELS = 900, 2700, 5
IDENTITY = {"grid_sha256": "g", "configuration_sha256": "c", "layouts_sha256": "l", "part_sha256": "p"}
SCHEDULE = {"steps": 20, "valid_times": {10: "2026-12-19_13:00:00"}}


def layouts(count, seed=1):
    """``count`` ranks that own the mesh once between them, each with halo cells and edges of its neighbours after them."""
    rng = np.random.default_rng(seed + count)
    out = []
    owner = {"cells": rng.integers(0, count, CELLS), "edges": rng.integers(0, count, EDGES)}
    for rank in range(count):
        held = {}
        for name, own in owner.items():
            mine, others = np.flatnonzero(own == rank), np.flatnonzero(own != rank)
            halo = rng.permutation(others)[: 60 + 7 * rank] if count > 1 else others
            held[name] = (np.append(mine, halo).astype(np.int32), len(mine))
        out.append(SimpleNamespace(cell_l2g=held["cells"][0], edge_l2g=held["edges"][0], n_owned_cells=held["cells"][1],
                                   n_owned_edges=held["edges"][1]))
    return out


def field(size, *lead, kind=np.float32, seed=0):
    return np.random.default_rng(seed + size + sum(lead)).normal(size=(*lead, size)).astype(kind)


def whole(garbage=0):
    """What one card holds of the state, the physics and the small carriers; ``garbage``: a limited area's extra column."""
    n = CELLS + garbage
    state = {"time_seconds": 3600.0, "scalars": field(CELLS, 6, LEVELS),
             **{name: field(EDGES if name in _EDGE_FIELDS else CELLS, LEVELS) for name in ("rho", "rho_theta", "rho_u", "rho_w")},
             "saved": {name: field(EDGES if name in _EDGE_FIELDS else CELLS, LEVELS, seed=3) for name in _SAVED}}
    pool = {"schema": "pool/v1", "ncol": n, "nlev": LEVELS, "kdt": 10, "olr": field(n), "surface": field(n, 40),
            "views": ["a", "b"], "scalars": {"im": np.int32(n), "solhr": np.float64(1.5), "flag": True, "none": None},
            "arrays": {"by_column_first": field(n, 4).T, "seed": np.arange(n), "table": np.arange(17.0), "zero": np.array(2.0)}}
    backend = {"schema": "s", "identity": {"arwen_commit": "x", "constructor_identity_sha256": "whole"},
               "seam": {"identity": {"n_columns": n, "dt": 360.0},
                        "arrays": {"fields/tslb": field(n, 4, 1), "scratch/rain": field(n, 1)},
                        "scalars": {"step_index": 10, "ysu_nan_guard_fires": 0, "gfs_v17_host": pool}},
               "adapter": {"gwdo_calls": 0}, "lagged_heating": {"rt_diabatic_tend": field(n, LEVELS)}}
    return {"state": state, "backend_state": backend, "forcing": None,
            "stochastic": {"coefficients": field(30, 2), "draw": 4, "time": 3600.0},
            "uh_layers": {"0-3": field(CELLS), "2-5": field(CELLS, seed=9)},
            "wind_max": {"wind_speed_10m_max": field(CELLS, seed=11)}, "gfs_history": {"n": CELLS, "ave": {"t": field(CELLS)}}}


def equal(a, b, path=""):
    if isinstance(a, dict):
        assert set(a) - {rs.CUT, rs.COLUMNS} == set(b) - {rs.CUT, rs.COLUMNS}, path
        for name in set(a) - {rs.CUT, rs.COLUMNS}:
            equal(a[name], b[name], f"{path}/{name}")
    elif isinstance(a, np.ndarray):
        assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes(), path
    else:
        assert a == b, path


def checkpoint(path, ranks, garbage=0):
    """A checkpoint as ``ranks`` write it: the whole mesh's words on their own columns."""
    every = rs._every(CELLS, EDGES)
    source = {"ranks": [{**whole(garbage), rs.COLUMNS: every}]}
    restart.write(path, entries=rs.cut(source, [rs.columns(rank) for rank in ranks]), expected=IDENTITY, step=10, dt=360.0,
                  schedule=SCHEDULE, extra={"iau_window": {"hours": 6}})
    return pickle.loads(path.read_bytes())


@pytest.mark.parametrize("garbage", [0, 1])
@pytest.mark.parametrize("written,asked", [(2, 1), (3, 2), (2, 4)])
def test_every_word_reaches_its_column(tmp_path, written, asked, garbage):
    held = checkpoint(tmp_path / "ck.pkl", layouts(written), garbage)
    fresh = layouts(asked, seed=5)
    expected = {**IDENTITY, "layouts_sha256": "other", "part_sha256": "other"}
    resumed = rs.for_ranks(held, fresh, expected)
    assert restart.validate(resumed, expected=expected, schedule=SCHEDULE, rank_count=asked) == 10
    assert resumed["iau_window"] == {"hours": 6} and resumed["step"] == 10
    source = whole(garbage)
    for entry, rank in zip(resumed["ranks"], fresh):
        cells = np.append(rank.cell_l2g, CELLS) if garbage else rank.cell_l2g
        assert np.array_equal(entry["state"]["rho_u"], source["state"]["rho_u"][:, rank.edge_l2g])
        assert np.array_equal(entry["state"]["scalars"], source["state"]["scalars"][:, :, rank.cell_l2g])
        pool = entry["backend_state"]["seam"]["scalars"]["gfs_v17_host"]
        whole_pool = source["backend_state"]["seam"]["scalars"]["gfs_v17_host"]
        assert np.array_equal(pool["surface"], whole_pool["surface"][:, cells]) and pool["ncol"] == len(cells)
        assert np.array_equal(pool["arrays"]["by_column_first"], whole_pool["arrays"]["by_column_first"][cells])
        assert np.array_equal(pool["arrays"]["table"], np.arange(17.0)) and pool["scalars"]["im"] == len(cells)
        assert np.array_equal(entry["stochastic"]["coefficients"], source["stochastic"]["coefficients"])
    one = rs.for_one_card(held, schema=CHECKPOINT_SCHEMA, n_cells=CELLS, n_edges=EDGES, expected=rs.host_identity(IDENTITY))
    equal(one["backend_state"], source["backend_state"])
    equal(one["uh_layers"], source["uh_layers"])
    assert np.array_equal(one["state"].rho_theta, source["state"]["rho_theta"]) and one["iau_window"] == {"hours": 6}
    assert np.array_equal(one["saved_diagnostics"].normal_velocity, source["state"]["saved"]["normal_velocity"])
    back = rs.for_ranks({**one, rs.HOST_IDENTITY: rs.host_identity(IDENTITY)}, fresh, expected)   # and onto several again
    for a, b in zip(back["ranks"], resumed["ranks"]):
        equal(a, b)


def test_the_same_partition_resumes_untouched(tmp_path):
    held = checkpoint(tmp_path / "ck.pkl", layouts(2))
    assert rs.for_ranks(held, layouts(2), IDENTITY) is held
    other = {**IDENTITY, "configuration_sha256": "another", "layouts_sha256": "q"}
    assert rs.for_ranks(held, layouts(2, seed=5), other) is held      # validate names what differs
    with pytest.raises(ValueError, match="configuration_sha256"):
        rs.for_one_card(held, schema=CHECKPOINT_SCHEMA, n_cells=CELLS, n_edges=EDGES, expected=rs.host_identity(other))


def test_a_leaf_nothing_places_is_refused_by_name(tmp_path):
    held = checkpoint(tmp_path / "ck.pkl", layouts(2))
    held["ranks"][1]["backend_state"]["seam"]["arrays"]["odd"] = np.arange(7.0)
    held["ranks"][0]["backend_state"]["seam"]["arrays"]["odd"] = np.arange(8.0)
    with pytest.raises(rs.CannotCut, match="backend_state/seam/arrays/odd"):
        rs.cut(held, [rs._every(CELLS, EDGES)])
    held["ranks"][1]["backend_state"]["seam"]["arrays"].pop("odd")
    with pytest.raises(rs.CannotCut, match="only some of the cards hold odd"):
        rs.cut(held, [rs._every(CELLS, EDGES)])


def test_the_strongest_wind_is_let_go_where_a_card_has_none(tmp_path):
    """An output field never stops a forecast (woof.hex.wind_max): a card whose field failed writes no words of it."""
    held = checkpoint(tmp_path / "ck.pkl", layouts(2))
    held["ranks"][1]["wind_max"] = {}
    assert rs.cut(held, [rs._every(CELLS, EDGES)])[0]["wind_max"] == {}


def test_one_cards_leaf_of_unknown_columns_is_refused_and_a_table_is_not():
    """One card's checkpoint has no second copy that would show a leaf of its land columns alone, say, to be its own."""
    source = {"ranks": [{**whole(), rs.COLUMNS: rs._every(CELLS, EDGES)}]}
    onto = [rs.columns(rank) for rank in layouts(2)]
    arrays = source["ranks"][0]["backend_state"]["seam"]["scalars"]["gfs_v17_host"]["arrays"]
    arrays["bands"] = np.arange(1023.0)
    cut = rs.cut(source, onto)
    assert cut[1]["backend_state"]["seam"]["scalars"]["gfs_v17_host"]["arrays"]["bands"].shape == (1023,)
    arrays["land_only"] = np.arange(1024.0)
    with pytest.raises(rs.CannotCut, match="land_only: shape .1024,. is on neither cells nor edges"):
        rs.cut(source, onto)


def test_the_physics_takes_this_ranks_names_and_no_others():
    live = {"arwen_commit": "x", "constructor_identity_sha256": "mine", "n_columns": 7}
    written = {"arwen_commit": "x", "constructor_identity_sha256": "theirs", "n_columns": 9}
    assert rs.rebind(written, live) == live
    assert rs.rebind({**written, "arwen_commit": "y"}, live) != live


def test_the_door_lets_any_count_through(tmp_path, monkeypatch):
    path = tmp_path / "ck.pkl"
    checkpoint(path, layouts(2))
    monkeypatch.setattr(pickle, "load", lambda *a, **k: pytest.fail("the whole checkpoint was read for its count"))
    assert restart_ranks.any_count(path) and restart_ranks.written_on(path) == 2
    fd._checkpoint_count(SimpleNamespace(restart_from=path, samehost_devices="0,1,2,3"))
    monkeypatch.setattr(samehost, "card_free_memory", lambda n: {0: (30 << 30, 32 << 30)})
    monkeypatch.setattr(samehost, "visible_card_memory", lambda: (32 << 30,))
    assert samehost.resumed_cards(SimpleNamespace(restart_from=path)) is None      # one card left: chosen as for any run

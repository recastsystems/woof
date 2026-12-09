# SPDX-License-Identifier: Apache-2.0
"""Regression tests for multi-step CuPy pool reuse in rank_gather (from_views, cut_terms, gather_allocs,
gather_copy, owned_copy, local_allocs, and 1-based alloc-map boundaries)."""
from __future__ import annotations

import json
import numpy as np

from woof.hex.ad import rank_gather as rg

L2G = [[0, 1, 2, 3], [3, 4, 5, 2]]
OWNED = 3


def _view(alloc, offset, shape):
    strides, acc = [], 4
    for s in reversed(shape):
        strides.insert(0, acc)
        acc *= s
    return {"allocation": alloc, "offset": offset, "shape": list(shape), "strides": strides, "dtype": "float32"}


def _views_and_owners():
    ranks, owners = [], []
    for k, l2g in enumerate(L2G):
        b = {
            "fields.A": {"native": _view(10, 0, [2, 7]), "rank": _view(100 + k, 0, [2, 5]),
                         "entity_axis": [1, "cell", "local", 1]},
            "fields.R": {"native": _view(10, 56, [3]), "rank": _view(100 + k, 40, [3]), "entity_axis": None},
            "fields.B": {"native": _view(11, 8, [7, 2]), "rank": _view(200 + k, 4, [5, 2]),
                         "entity_axis": [0, "cell", "local", 1]},
        }
        ranks.append({"rank": k, "boundaries": {"0": b, "12": b}})
        owners.append({
            "cell_l2g": np.asarray(l2g), "n_owned_cells": OWNED,
            "edge_l2g": np.asarray([0]), "n_owned_edges": 1,
            "vertex_l2g": np.asarray([0]), "n_owned_vertices": 1,
        })
    return {"ranks": ranks, "steps": ["0", "12"]}, owners


def _make_two_rank_maps(tmp_path):
    """Two ranks with a reused global pool allocation 398 holding theta_m at step 5 and step 11."""
    maps = []
    # Global 6 cells: r0 owns [0,1,2] + halo [3]; r1 owns [3,4,5] + halo [2]
    spec = [
        (0, 3, [0, 1, 2, 3], 729, 794),
        (1, 3, [3, 4, 5, 2], 865, 716),
    ]
    for r, own, l2g, alloc_s5, alloc_s11 in spec:
        rdir = tmp_path / f"plan-r{r}"
        rdir.mkdir(parents=True, exist_ok=True)
        (rdir / "plan.json").write_text('{"schema":"test"}\n', encoding="utf-8")
        np.asarray(l2g, dtype="<i4").tofile(rdir / "l2g-cell.i32")
        doc = {
            "schema": rg.SCHEMA,
            "rank": r,
            "ranks": 2,
            "steps": [0, 5, 11],
            "entities": {
                "cell": {"l2g": "l2g-cell.i32", "owned": own, "local": len(l2g)},
            },
            "fields": {
                "theta_m": {
                    "grid": "cell",
                    "global": [
                        {"alloc": 398, "offset": 0, "shape": [2, 6], "strides": [24, 4], "axis": 1, "step": 5},
                        {"alloc": 398, "offset": 0, "shape": [2, 6], "strides": [24, 4], "axis": 1, "step": 11},
                    ],
                    "local": [
                        {"alloc": alloc_s5, "offset": 0, "shape": [2, 4], "strides": [16, 4], "axis": 1, "count": 4, "step": 5},
                        {"alloc": alloc_s11, "offset": 0, "shape": [2, 4], "strides": [16, 4], "axis": 1, "count": 4, "step": 11},
                    ],
                }
            },
        }
        (rdir / rg.FILE).write_text(json.dumps(doc), encoding="utf-8")
        maps.append((rdir, rg.load(rdir)))
    return maps


def test_cut_terms_filters_reused_pool_by_step(tmp_path):
    maps = _make_two_rank_maps(tmp_path)
    # Global objective at step 11 on alloc 398: 12 words summing to 1.0
    terms = [[398, w, 1.0 / 12.0] for w in range(12)]

    # Without step filter, reused pool allocs from step 5 leak into step 11 objective (2x weight bug)
    unfiltered_w = sum(t[2] for _, m in maps for t in rg.cut_terms(terms, m, owner_only=True))
    assert abs(unfiltered_w - 2.0) < 1e-12

    # With step=11, each owned word is placed exactly once on step 11's local allocation
    r0 = rg.cut_terms(terms, maps[0][1], owner_only=True, step=11)
    r1 = rg.cut_terms(terms, maps[1][1], owner_only=True, step=11)
    assert len(r0) + len(r1) == 12
    assert abs(sum(t[2] for t in r0) + sum(t[2] for t in r1) - 1.0) < 1e-15
    assert {t[0] for t in r0} == {794}
    assert {t[0] for t in r1} == {716}


def test_write_rank_alloc_map_uses_one_based_boundaries(tmp_path):
    maps = _make_two_rank_maps(tmp_path)
    am_path = rg.write_rank_alloc_map(maps[0][0], maps[0][1])
    am = json.loads(am_path.read_text(encoding="utf-8"))
    # step 5 -> boundary "6", step 11 -> boundary "12" (matches 1-card recorder convention)
    assert set(am["boundaries"].keys()) == {"6", "12"}
    assert am["boundaries"]["12"]["theta_m"]["allocation"] == 794


def test_repeated_boundary_address_remains_addressable_without_double_counting():
    """Exact scenario 1 from map-repro.log: same physical words at steps 0 and 12."""
    views, owners = _views_and_owners()
    maps = rg.from_views(views, owners)
    term = [[10, 2, 1.0]]  # cell 2, owned by rank 0 and a halo on rank 1
    for step in [0, 12, None]:
        assert [rg.cut_terms(term, m, True, step=step) for m in maps] == [[[100, 2, 1.0]], []]
        # Direction term (owner_only=False) hits both rank 0 (owner at word 2) and rank 1 (halo at word 3), once each
        assert [rg.cut_terms(term, m, False, step=step) for m in maps] == [[[100, 2, 1.0]], [[101, 3, 1.0]]]


def test_rank_mapping_follows_relocated_local_copy_at_repeated_global_address(tmp_path):
    """Exact scenario 2 from map-repro.log: global alloc 10 stays 10, local relocates 100+r -> 800+r at step 12."""
    views, owners = _views_and_owners()
    for rank, rv in enumerate(views["ranks"]):
        initial = rv["boundaries"]["0"]
        final = dict(initial["fields.A"], rank=_view(800 + rank, 0, [2, 5]))
        rv["boundaries"]["12"] = dict(initial, **{"fields.A": final})
    maps = rg.from_views(views, owners)
    term = [[10, 2, 1.0]]
    assert [rg.cut_terms(term, m, True, step=0) for m in maps] == [[[100, 2, 1.0]], []]
    assert [rg.cut_terms(term, m, True, step=12) for m in maps] == [[[800, 2, 1.0]], []]
    assert [rg.cut_terms(term, m, False, step=12) for m in maps] == [[[800, 2, 1.0]], [[801, 3, 1.0]]]
    assert rg.local_allocs(maps[0], [10], step=0) == [100]
    assert rg.local_allocs(maps[0], [10], step=12) == [100, 800]  # 100 still holds fields.R at step 12; 800 holds fields.A

    # Save & verify write_rank_alloc_map captures both boundaries ("1" -> 100, "13" -> 800)
    for r, m in enumerate(maps):
        rd = tmp_path / f"rk-r{r}"
        rg.save(m, rd)
        (rd / "plan.json").write_text('{"schema":"test"}\n', encoding="utf-8")
        am = json.loads(rg.write_rank_alloc_map(rd).read_text(encoding="utf-8"))
        assert am["boundaries"]["1"]["fields.A"]["allocation"] == 100 + r
        assert am["boundaries"]["13"]["fields.A"]["allocation"] == 800 + r


def test_multi_step_gather_allocs_and_gather_copy_no_double_counting():
    """Verify gather_allocs, gather_copy, and owned_copy do not double-count repeated addresses and follow relocations."""
    views, owners = _views_and_owners()
    maps_same = rg.from_views(views, owners)
    rng = np.random.default_rng(42)
    buf = {(k, a): rng.standard_normal(13).astype(np.float32) for k in range(2) for a in (100 + k, 200 + k)}

    g_none, _ = rg.gather_allocs(maps_same, [10], lambda r, a: buf[(r, a)], {10: 17}, step=None)
    g_0, _ = rg.gather_allocs(maps_same, [10], lambda r, a: buf[(r, a)], {10: 17}, step=0)
    g_12, _ = rg.gather_allocs(maps_same, [10], lambda r, a: buf[(r, a)], {10: 17}, step=12)
    np.testing.assert_array_equal(g_none[10], g_0[10])
    np.testing.assert_array_equal(g_12[10], g_0[10])

    c_none = rg.gather_copy(maps_same, 10, 0, lambda r, a: buf[(r, a)], step=None)
    c_0 = rg.gather_copy(maps_same, 10, 0, lambda r, a: buf[(r, a)], step=0)
    c_12 = rg.gather_copy(maps_same, 10, 0, lambda r, a: buf[(r, a)], step=12)
    np.testing.assert_array_equal(c_none, c_0)
    np.testing.assert_array_equal(c_12, c_0)

    # Relocated local copy at step 12: gather_copy / owned_copy / gather_allocs follow 800+k
    views_rel, owners_rel = _views_and_owners()
    for rank, rv in enumerate(views_rel["ranks"]):
        initial = rv["boundaries"]["0"]
        final = dict(initial["fields.A"], rank=_view(800 + rank, 0, [2, 5]))
        rv["boundaries"]["12"] = dict(initial, **{"fields.A": final})
    maps_rel = rg.from_views(views_rel, owners_rel)
    for k in range(2):
        buf[(k, 800 + k)] = (buf[(k, 100 + k)] * 3.0).astype(np.float32)

    c_rel_0 = rg.gather_copy(maps_rel, 10, 0, lambda r, a: buf[(r, a)], step=0)
    c_rel_12 = rg.gather_copy(maps_rel, 10, 0, lambda r, a: buf[(r, a)], step=12)
    np.testing.assert_allclose(c_rel_12, c_rel_0 * 3.0, rtol=1e-6, atol=1e-6)

    o_rel_0 = rg.owned_copy(maps_rel, 10, 0, lambda r, a: buf[(r, a)], step=0)
    o_rel_12 = rg.owned_copy(maps_rel, 10, 0, lambda r, a: buf[(r, a)], step=12)
    np.testing.assert_allclose(o_rel_12[:, :6], o_rel_0[:, :6] * 3.0, rtol=1e-6, atol=1e-6)

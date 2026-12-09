# SPDX-License-Identifier: Apache-2.0
"""woof.hex.ad.rank_map: the rank maps of a fresh split recording, written from the one-card plan and the rank plans
by matching start words through the rank layouts, and end steps by the launch that writes them. CPU only."""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex.ad import rank_gather as rg
from woof.hex.ad import rank_map as rm

# A limited-area mesh of 6 cells (plus the padding cell), 8 edges (plus padding), 4 vertices, 2 levels, in two ranks.
NC, NE, NV, L = 6, 8, 4, 2
LAYOUTS = [  # rank layout j: owned first, then halo
    SimpleNamespace(cell_l2g=[0, 1, 2, 3], n_owned_cells=3, n_local_cells=4,
                    edge_l2g=[0, 1, 2, 3, 4], n_owned_edges=4, n_local_edges=5,
                    vertex_l2g=[0, 1, 2], n_owned_vertices=2, n_local_vertices=3),
    SimpleNamespace(cell_l2g=[3, 4, 5, 2], n_owned_cells=3, n_local_cells=4,
                    edge_l2g=[4, 5, 6, 7, 3], n_owned_edges=4, n_local_edges=5,
                    vertex_l2g=[2, 3, 1], n_owned_vertices=2, n_local_vertices=3),
]
for _ly in LAYOUTS:
    _ly._global_cells, _ly._global_edges, _ly._global_vertices = NC, NE, NV


def _write_plan(d: Path, allocs: dict, blocks: dict, alloc_map: dict | None = None) -> None:
    (d / "recording" / "payloads").mkdir(parents=True)
    entries = []
    for aid, words in allocs.items():
        raw = np.asarray(words, "<f4").tobytes()
        sha = hashlib.sha256(raw).hexdigest()
        (d / "recording" / "payloads" / f"{sha}.gz").write_bytes(gzip.compress(raw))
        entries.append({"id": aid, "bytes": len(raw), "initial": {"bytes": len(raw), "encoding": "gzip",
                                                                  "path": f"recording/payloads/{sha}.gz"}})
    (d / "plan.json").write_text(json.dumps({"allocations": entries, "blocks": blocks}))
    if alloc_map is not None:
        (d / "alloc-map.json").write_text(json.dumps(alloc_map))


def _view(alloc, shape, offset=0):
    return {"allocation": alloc, "offset": offset, "shape": shape, "strides": rm._c_strides(shape)}


def _kernel(fn, alloc, offset=0):
    return {"kind": "kernel", "function": fn, "arguments": [{"bytes_hex": "00"}, {"target": {"allocation": alloc,
                                                                                         "offset": offset}}]}


@pytest.fixture
def case(tmp_path):
    rng = np.random.default_rng(3)
    theta = rng.standard_normal((L, NC + 1)).astype("<f4")
    wind = rng.standard_normal((L, NE + 1)).astype("<f4")
    vort = rng.standard_normal((L, NV)).astype("<f4")
    native = tmp_path / "one"
    native.mkdir()
    amap = {"fields": {"theta_m": _view(1, [L, NC + 1]), "normal_velocity": _view(2, [L, NE + 1]),
                       "vorticity": _view(3, [L, NV], offset=8)},
            "boundaries": {"2": {"normal_velocity": {"allocation": 5, "offset": 16}}}}
    # allocation 4 holds the same start words as the wind (2): the copy the step reads, another role
    _write_plan(native, {1: theta.ravel(), 2: wind.ravel(), 3: np.r_[[7.0, 7.0], vort.ravel()], 4: wind.ravel(),
                         5: np.zeros(40)},
                {"step_01": [_kernel("copy_u", 4), _kernel("set_u", 2), _kernel("advance", 5, 16),
                             _kernel("diag", 9)]}, amap)
    prefix = tmp_path / "split"
    # rank plan 0 holds layout 1 and rank plan 1 layout 0: the splitter's thread order is not the partition's
    for k, ly in enumerate([LAYOUTS[1], LAYOUTS[0]]):
        d = Path(f"{prefix}-r{k}")
        d.mkdir()
        th = np.concatenate([theta[:, ly.cell_l2g], theta[:, NC:]], axis=1)          # local cells + padding
        wi = np.concatenate([wind[:, ly.edge_l2g], wind[:, NE:]], axis=1)
        vo = vort[:, ly.vertex_l2g[:ly.n_owned_vertices]]                            # owned vertices only, in a slab
        decoy = th + 1.0                                                              # same size, other words
        # the rank's copy of allocation 4 (18+k) comes before its wind (20+k) and holds the same words
        _write_plan(d, {30 + k: decoy.ravel(), 10 + k: th.ravel(), 18 + k: wi.ravel(), 20 + k: wi.ravel(),
                        40 + k: np.r_[np.ones(3), vo.ravel(), np.ones(1100)], 50 + k: np.zeros(40)},
                    {"step_01": [_kernel("copy_u", 18 + k), _kernel("set_u", 20 + k),
                                 _kernel("advance", 50 + k, 4 * (k + 1)), _kernel("diag", 60)]})
    return native, prefix, theta, wind


def test_the_maps_are_written_for_a_fresh_split_with_the_rank_order_found(case):
    native, prefix, theta, wind = case
    dirs = rm.rg_dirs(prefix, 2)
    docs = rm.initial_maps(native, dirs, list(LAYOUTS), say=lambda m: None)
    rm.add_end_steps(native, dirs, docs, [1], say=lambda m: None)
    rm.write(docs, dirs)
    maps = [rg.load(d) for d in dirs]
    # rank plan 0 holds layout 1's cells, rank plan 1 layout 0's
    assert maps[0]["entities"]["cell"]["_l2g"].tolist() == [3, 4, 5, 2]
    assert maps[1]["entities"]["cell"]["_l2g"].tolist() == [0, 1, 2, 3]
    for k, m in enumerate(maps):
        th, nv, vo = (m["fields"][n] for n in ("theta_m", "normal_velocity", "vorticity"))
        assert [c["alloc"] for c in th["local"]] == [10 + k]          # never the decoy of the same size
        assert th["local"][0]["count"] == 4 and th["local"][0]["shape"] == [L, 5]
        assert [(c["alloc"], c.get("step")) for c in nv["local"]] == [(20 + k, 0), (50 + k, 1)]
        assert nv["local"][1]["offset"] == 4 * (k + 1) and nv["global"][1]["offset"] == 16
        assert vo["local"][0]["alloc"] == 40 + k and vo["local"][0]["offset"] == 12 and vo["local"][0]["count"] == 2
        assert m["steps"] == [0, 1] and m["global_plan"]["plan_sha256"]
        am = json.loads((dirs[k] / "alloc-map.json").read_text())
        assert am["fields"]["normal_velocity"]["allocation"] == 20 + k
        assert am["boundaries"]["2"]["normal_velocity"] == {"allocation": 50 + k, "offset": 4 * (k + 1)}


def test_a_gathered_start_gradient_is_the_one_card_layout_summed_over_owned_and_halo(case):
    native, prefix, theta, wind = case
    dirs = rm.rg_dirs(prefix, 2)
    rm.write(rm.initial_maps(native, dirs, list(LAYOUTS), say=lambda m: None), dirs)
    maps = [rg.load(d) for d in dirs]
    # plant the rank-local start-wind cotangent 1 on every owned edge, 0.5 on every halo copy
    local = {}
    for k, m in enumerate(maps):
        e = m["entities"]["edge"]
        g = np.zeros((L, e["local"] + 1), "<f4")
        g[:, :e["owned"]] = 1.0
        g[:, e["owned"]:e["local"]] = 0.5
        local[(k, 20 + k)] = g.ravel()
    grads, _ = rg.gather_allocs(maps, [2], lambda r, a: local[(r, a)], {2: L * (NE + 1)})
    got = grads[2].reshape(L, NE + 1)
    want = np.zeros(NE + 1)
    want[:NE] = 1.0
    want[[3, 4]] = 1.5        # the two edges each rank holds as the other's halo
    np.testing.assert_array_equal(got, np.tile(want, (L, 1)).astype("<f4"))


def test_a_rank_plan_from_another_partition_is_refused_by_name(case):
    native, prefix, *_ = case
    other = [SimpleNamespace(**{**vars(ly), "cell_l2g": list(reversed(ly.cell_l2g))}) for ly in LAYOUTS]
    with pytest.raises(rm.RankMapError, match="rank plan 0: no layout"):
        rm.initial_maps(native, rm.rg_dirs(prefix, 2), other, say=lambda m: None)


def test_ensure_leaves_an_existing_map_alone(case, monkeypatch):
    native, prefix, *_ = case
    dirs = rm.rg_dirs(prefix, 2)
    (dirs[0] / rg.FILE).write_text("{}")
    monkeypatch.setattr(rm, "build", lambda *a, **k: pytest.fail("rebuilt a map that was there"))
    assert rm.ensure(native, prefix, 2, native / "grid.nc") is None


def test_the_door_writes_the_maps_of_rank_plans_given_without_them(case, monkeypatch, tmp_path):
    from woof.hex import ad_doors as d
    native, prefix, *_ = case
    grid = tmp_path / "grid.nc"
    grid.write_bytes(b"")
    monkeypatch.setattr(rm, "load_layouts", lambda *a, **k: list(LAYOUTS))
    made = d.ensure_rank_maps(native, prefix, 2, grid, 1, "adjoint-test")
    assert made["steps"] == [0, 1] and made["fields"] == 3
    maps = [rg.load(x) for x in rm.rg_dirs(prefix, 2)]
    assert rg.refuse_other_plan(maps, native)   # the maps name the one-card plan they were made from
    assert d.ensure_rank_maps(native, prefix, 2, grid, 1, "adjoint-test") is None   # once


def test_a_field_whose_start_words_sit_in_two_allocations_pairs_by_role_not_by_order(case):
    """The edge wind's start words sit in the field's allocation and in the copy a step reads; the order rule took
    the first one found (the copy), so a split start gradient read another allocation's cotangent."""
    native, prefix, *_ = case
    dirs = rm.rg_dirs(prefix, 2)
    moved = {}
    role = rm.initial_maps(native, dirs, list(LAYOUTS), say=lambda m: None, report=moved)
    order = rm.initial_maps(native, dirs, list(LAYOUTS), say=lambda m: None, pairing="order")
    assert [m["fields"]["normal_velocity"]["local"][0]["alloc"] for m in role] == [20, 21]
    assert [m["fields"]["normal_velocity"]["local"][0]["alloc"] for m in order] == [18, 19]
    assert sorted(moved) == ["normal_velocity"] and moved["normal_velocity"][0]["candidates"][:2] == [18, 20]


def test_a_card_held_by_uuid_goes_to_the_rank_launcher_as_its_number(monkeypatch):
    """Inside a pool lease CUDA_VISIBLE_DEVICES is a UUID; the launcher takes card numbers."""
    import subprocess
    from woof.hex import ad_doors as d
    out = "0, GPU-aaaa-1111\n1, GPU-bbbb-2222\n"
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=out))
    assert [d.physical_card(c) for c in ("GPU-bbbb-2222", "GPU-aaaa-1111", "1")] == ["1", "0", "1"]
    with pytest.raises(d.AdDoorError, match="not among this host's cards"):
        d.physical_card("GPU-cccc")


# ------------------------------------------------------------------------------------------- the recorded boundaries
def _state_case(tmp_path, extents=((4, 5), (3, 6))):
    """Two rank plans whose boundary record names each rank's wind and theta_m at boundaries 1 and 2."""
    d0 = tmp_path / "split-r0"
    d0.mkdir()
    cat = [{"id": a, "recorded_base": base, "bytes": 4096, "allocated_clock_ns": 0, "freed_clock_ns": None}
           for a, base in ((60, 10_000), (61, 20_000), (70, 30_000), (71, 40_000), (80, 50_000))]
    cat.append({"id": 90, "recorded_base": 30_000, "bytes": 4096, "allocated_clock_ns": 0, "freed_clock_ns": 5})
    (d0 / "catalog-a.json").write_text(json.dumps({"allocations": cat}))
    lines = []
    for k, (c, e) in enumerate(extents):
        for s, (u, th) in ((1, (10_000 + 64 * k, 20_000 + 64 * k)), (2, (30_000 + 128 * k, 50_000 + 256 * k))):
            lines.append({"step": s, "clock_ns": 10 * s, "fields": {"rho": {"base": th, "shape": [L, c + 1]}},
                          "saved_fields": {"theta_m": {"base": th, "shape": [L, c + 1]},
                                           "normal_velocity": {"base": u, "shape": [L, e + 1]}}})
    with gzip.open(d0 / rm.STATE, "wt") as f:
        f.write("".join(json.dumps(x) + "\n" for x in reversed(lines)))   # the record's line order says nothing
    docs = [{"entities": {"cell": {"local": c}, "edge": {"local": e}}} for c, e in extents]
    return [d0, tmp_path / "split-r1"], docs


def test_each_ranks_end_of_step_owner_is_read_from_the_recorded_boundaries(tmp_path):
    dirs, docs = _state_case(tmp_path)
    b = rm.state_boundaries(dirs, docs)
    assert b[0][2]["normal_velocity"] == (70, 0) and b[1][2]["normal_velocity"] == (70, 128)
    assert b[1][2]["theta_m"] == (80, 256) and b[0][1]["normal_velocity"] == (60, 0)   # 90 was freed at clock 5


def test_the_recorded_boundaries_refuse_what_they_cannot_tell_apart(tmp_path):
    dirs, docs = _state_case(tmp_path, extents=((4, 5), (4, 5)))
    with pytest.raises(rm.RankMapError, match="same local extents"):
        rm.state_boundaries(dirs, docs)
    assert rm.state_boundaries([tmp_path / "none-r0"], docs[:1]) is None   # a package without the record: the vote


def test_the_recorded_owner_wins_over_the_vote(case, monkeypatch):
    """The 30 km row: the vote paired the end-of-step-2 wind with a pool region a launch used during the step."""
    native, prefix, theta, wind = case
    dirs = rm.rg_dirs(prefix, 2)
    docs = rm.initial_maps(native, dirs, list(LAYOUTS), say=lambda m: None)
    monkeypatch.setattr(rm, "state_boundaries", lambda d, x: {k: {2: {"normal_velocity": (77 + k, 8)}} for k in range(2)})
    said = []
    rm.add_end_steps(native, dirs, docs, [1], say=said.append)
    for k in range(2):
        loc = docs[k]["fields"]["normal_velocity"]["local"]
        assert (loc[-1]["alloc"], loc[-1]["offset"], loc[-1]["step"]) == (77 + k, 8, 1)   # not the vote's 50 + k
    assert any("recorded boundary" in m for m in said)


def test_a_rank_alloc_map_names_the_fields_own_copy_at_each_boundary(tmp_path):
    """Two copies at step 0 (the field's allocation, then the physics' owned-columns copy): boundary 1 is the first."""
    d = tmp_path / "pk-r0"
    d.mkdir()
    (d / "plan.json").write_text("{}")
    doc = {"rank": 0, "ranks": 2, "entities": {"cell": {"owned": 3, "local": 4}},
           "fields": {"scalars": {"grid": "cell", "global": [], "local": [
               {"alloc": 22, "offset": 0, "shape": [2, 3, 5], "step": 0},
               {"alloc": 698, "offset": 0, "shape": [2, 3, 3], "step": 0},
               {"alloc": 793, "offset": 64, "shape": [2, 3, 5], "step": 2}]}}}
    am = json.loads(rg.write_rank_alloc_map(d, doc).read_text())
    assert am["fields"]["scalars"]["allocation"] == 22
    assert am["boundaries"]["1"]["scalars"] == {"allocation": 22, "offset": 0}
    assert am["boundaries"]["3"]["scalars"] == {"allocation": 793, "offset": 64}

"""Ensemble percentile maps (experimental, opt-in: the `percentile` products keyword).

WHAT BREAKAGE THIS PREVENTS: a percentile that is not numpy's (type 7) or that the Rust reducer and the CUDA kernel
compute differently; a new product on by default (with the keyword off every request, buffer and map is as before);
a newer Python sending percentile fields to an older rw_ensbatch (it refuses unknown request fields).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from woof.ensemble.batch_products import (DEFAULT_THRESHOLDS, PERCENTILE_FIELDS, PERCENTILE_LEVELS,
                                           PRODUCT_THRESHOLDS, FieldProducts, default_product_requests,
                                           product_memory_plan, with_percentile_products, with_percentiles)

ROSTERS = (1, 2, 5, 8, 16, 31)


def weighted_reference(stack, levels, weights):
    """Akinshin's weighted type 7 (arXiv 2304.07265) by its published form, written independently: each member's share is
    the part of a uniform distribution of width 1/n* that falls on its piece of the cumulative weight, n* Kish's
    effective number of members."""
    members, cells = stack.shape[0], int(np.prod(stack.shape[1:]))
    flat = stack.reshape(members, cells).astype(np.float64)
    weights = np.asarray(weights, np.float64)
    out = np.full((len(levels), cells), np.nan)
    for cell in range(cells):
        x = flat[:, cell]
        if not np.isfinite(x).all():
            continue
        keep = weights > 0
        order = np.argsort(x[keep], kind="stable")
        xs, ws = x[keep][order], weights[keep][order]
        effective = ws.sum() ** 2 / (ws ** 2).sum()
        t = np.concatenate(([0.0], np.cumsum(ws) / ws.sum()))
        for k, level in enumerate(levels):
            begin = level / 100.0 * (effective - 1.0) / effective
            share = np.diff(np.clip((t - begin) * effective, 0.0, 1.0))
            out[k, cell] = (share * xs).sum() / share.sum()
    return out.reshape((len(levels),) + stack.shape[1:])


def random_stack(members, rng, shape=(6, 7), *, ties=False, nan=False):
    if ties:
        stack = rng.integers(0, 4, size=(members,) + shape).astype(np.float32) * np.float32(2.5)
    else:
        stack = rng.uniform(-10, 50, size=(members,) + shape).astype(np.float32)
    if nan:
        stack[rng.integers(0, members), 1, 2] = np.nan
        stack[0, 3, 3] = np.inf
    return stack


# ---------------------------------------------------------------- table, request and plan (no native code)

def test_default_requests_carry_no_percentile_and_the_switch_adds_exactly_the_table():
    plain, _ = default_product_requests(PRODUCT_THRESHOLDS)
    assert all(r.percentiles == () for r in plain)
    assert all("percentiles" not in r.describe() for r in plain), "a default manifest row is unchanged"
    asked, _ = default_product_requests(PRODUCT_THRESHOLDS, percentile=True)
    assert [r.field for r in asked] == [r.field for r in plain]
    assert {r.field for r in asked if r.percentiles} == set(PERCENTILE_FIELDS) <= set(DEFAULT_THRESHOLDS)
    assert all(r.percentiles == PERCENTILE_LEVELS for r in asked if r.field in PERCENTILE_FIELDS)
    unchanged = [r for r in plain if r.field not in PERCENTILE_FIELDS]
    assert all(a is b for a, b in zip(with_percentile_products(unchanged), unchanged))
    assert with_percentiles(plain) == asked


def test_field_products_validate_and_round_trip_percentile_levels():
    request = FieldProducts("wind10", "m s-1", (10.0,), percentiles=(10, 50, 90))
    assert request.percentiles == (10.0, 50.0, 90.0)
    assert FieldProducts.from_description(json.loads(json.dumps(request.describe()))) == request
    for bad in ((10, 10), (-1,), (100.5,), (float("nan"),), (True,), "10"):
        with pytest.raises(ValueError):
            FieldProducts("wind10", "m s-1", percentiles=bad)


def test_memory_plan_adds_percentile_buffers_only_when_asked():
    shape = {"wind10": (4, 5)}
    plain = product_memory_plan((FieldProducts("wind10", "m s-1", (10.0,)),), shape, members=3)
    asked = product_memory_plan((FieldProducts("wind10", "m s-1", (10.0,), percentiles=PERCENTILE_LEVELS),),
                                shape, members=3)
    extra = {(a.name, tuple(a.shape)) for a in asked.arrays} - {(a.name, tuple(a.shape)) for a in plain.arrays}
    assert extra == {("wind10:percentiles", (5,)), ("wind10:percentile", (5, 4, 5))}
    assert [a.name for a in plain.arrays] == [a.name for a in asked.arrays if "percentile" not in a.name]


def test_weighted_reference_is_type_7_at_equal_weights():
    rng = np.random.default_rng(3)
    for members in ROSTERS:
        stack = random_stack(members, rng, ties=members % 2 == 0)
        np.testing.assert_allclose(weighted_reference(stack, PERCENTILE_LEVELS, np.ones(members)),
                                   np.percentile(stack.astype(np.float64), PERCENTILE_LEVELS, axis=0), rtol=1e-12, atol=1e-12)


def test_the_order_of_the_members_does_not_matter_and_the_hand_values_hold():
    """Item 19, 23 Dec 2026: one dry member with six times the weight of the seven others gave a 90th percentile of rain
    between 4.1 and 9.8 mm, by which of the five dry members was listed as the heavy one."""
    rain = np.array([0, 0, 0, 0, 0, 4, 9, 20], np.float32)[:, None, None]
    for heavy in range(5):
        weights = np.ones(8)
        weights[heavy] = 6
        got = weighted_reference(rain, (75.0, 90.0), weights)[:, 0, 0]
        np.testing.assert_allclose(got, (0.70, 4.12), atol=0.005)


# ---------------------------------------------------------------- the switch and its doors

def test_products_keyword_and_single_run_spelling():
    from woof import rustwx
    from woof.ensemble.production import products_percentile
    assert products_percentile("all,percentile") and products_percentile(["all", "Percentile"])
    assert not any(products_percentile(v) for v in (None, "", "all", "all,experimental", "none"))
    assert rustwx.single_run_products("all,percentile") == "all"
    assert rustwx.single_run_products("all,experimental,percentile") == "all,experimental"
    assert rustwx.single_run_products("all") == "all"
    assert "percentile" in rustwx.GROUP_KEYWORDS


def test_host_switch_turns_percentiles_on_unless_maps_are_off(monkeypatch, tmp_path):
    from datetime import datetime
    from woof.ensemble.batch_product_output import HeadlineDiagnosticCollector
    from woof.ensemble.production import PERCENTILES_ENV, products_percentile
    monkeypatch.delenv(PERCENTILES_ENV, raising=False)
    monkeypatch.delenv("WOOF_ENSEMBLE_MAPS", raising=False)
    assert not products_percentile() and not products_percentile("all")
    for value in ("on", "1", "TRUE", " On "):
        monkeypatch.setenv(PERCENTILES_ENV, value)
        assert products_percentile() and products_percentile("all")
        assert not products_percentile("none")
    for value in ("off", "0", "yes", ""):
        monkeypatch.setenv(PERCENTILES_ENV, value)
        assert not products_percentile()
    monkeypatch.setenv(PERCENTILES_ENV, "on")
    collector = HeadlineDiagnosticCollector(tmp_path / "env", members=2, renderer=tmp_path / "r",
                                            start_time=datetime(2026, 12, 13), array_module=np)
    assert collector.percentile and "percentile" in collector.render_products
    monkeypatch.setenv("WOOF_ENSEMBLE_MAPS", "none")
    assert not products_percentile("all,percentile")
    monkeypatch.delenv("WOOF_ENSEMBLE_MAPS")
    monkeypatch.delenv(PERCENTILES_ENV)
    collector = HeadlineDiagnosticCollector(tmp_path / "unset", members=2, renderer=tmp_path / "r",
                                            start_time=datetime(2026, 12, 13), array_module=np)
    assert not collector.percentile and "percentile" not in collector.render_products


def test_percentile_probe_reads_the_renderer_token(tmp_path, monkeypatch):
    from woof import rustwx
    for line, wanted in ((rustwx.RESIDENT_ENSEMBLE_ABI.replace("\tRENDERED", "\tnmep\tlpmm\tpercentile\tRENDERED"), None),
                         (rustwx.RESIDENT_ENSEMBLE_ABI, "no ensemble percentiles")):
        binary = tmp_path / f"rw_ensbatch-{len(line)}"
        binary.write_text(f"#!/bin/sh\nprintf '%s\\n' '{line}'\n")
        binary.chmod(0o755)
        monkeypatch.setenv("WOOF_RW_ENSBATCH", str(binary))
        reason = rustwx.ensemble_percentile_unavailable()
        assert (reason is None) if wanted is None else (wanted in reason)


def test_collector_switch_attaches_levels_and_the_map_kind(tmp_path):
    from woof.ensemble.batch_product_output import HeadlineDiagnosticCollector
    from datetime import datetime
    start = datetime(2026, 12, 13)
    off = HeadlineDiagnosticCollector(tmp_path / "off", members=2, renderer=tmp_path / "r", start_time=start,
                                      array_module=np)
    assert off.percentile is False and all(not r.percentiles for r in off.requests)
    assert "percentile" not in off.render_products
    on = HeadlineDiagnosticCollector(tmp_path / "on", members=2, renderer=tmp_path / "r", start_time=start,
                                     array_module=np, percentile=True)
    assert on.percentile is True and on.percentile_unavailable is None
    assert {r.field for r in on.requests if r.percentiles} == set(PERCENTILE_FIELDS)
    assert on.render_products == off.render_products + ("percentile",)
    none = HeadlineDiagnosticCollector(tmp_path / "none", members=2, renderer=tmp_path / "r", start_time=start,
                                       array_module=np, percentile=True, render_products=())
    assert none.render_products == ()
    # The hex door: its own requests and the map kind in render_products, no other keyword.
    hex_requests = default_product_requests(DEFAULT_THRESHOLDS)[0]
    door = HeadlineDiagnosticCollector(tmp_path / "hex", members=2, renderer=tmp_path / "r", start_time=start,
                                       array_module=np, requests=hex_requests, gpu_replay=True,
                                       render_products=("mean", "prob", "percentile"))
    assert door.percentile and {r.field for r in door.requests if r.percentiles} == set(PERCENTILE_FIELDS)
    assert door.render_products == ("mean", "prob", "percentile")


# ---------------------------------------------------------------- the Rust reducer against numpy

def _ensbatch():
    from woof import rustwx
    try:
        renderer = rustwx.find_ensemble_product_renderer(None)
    except Exception:
        return None
    if renderer is None or rustwx.ensemble_percentile_unavailable(renderer) is not None:
        return None
    return renderer


def _write_pack(path, stack, field, valid):
    from woof.io.classic_product import ClassicProduct
    with ClassicProduct(path) as writer:
        writer.createDimension("pack_member", stack.shape[0])
        writer.createDimension("south_north", stack.shape[1])
        writer.createDimension("west_east", stack.shape[2])
        writer.setncattr("ensemble_diagnostic_contract", "gpuwm-ensemble-diagnostic-spool.v1")
        writer.setncattr("valid_time", valid)
        writer.setncattr("ensemble_members", stack.shape[0])
        writer.createVariable("member_ids", "uint64", ("pack_member",))[:] = np.arange(stack.shape[0], dtype=np.uint64)
        variable = writer.createVariable(field, "float32", ("pack_member", "south_north", "west_east"))
        variable.units = "m s-1"
        variable[:] = stack


def rust_percentiles(renderer, tmp_path, stack, levels, weights=None):
    from woof import rustwx
    tmp_path.mkdir(parents=True, exist_ok=True)
    valid = "2026-12-13_00:00:00"
    pack = tmp_path / "pack.nc"
    _write_pack(pack, stack, "wind10", valid)
    request = FieldProducts("wind10", "m s-1", percentiles=levels)
    members = stack.shape[0]
    plan = product_memory_plan((request,), {"wind10": stack.shape[1:]}, members=members, include_pmm=True)
    outputs, _ = rustwx.reduce_ensemble_diagnostics(renderer, packs=[{"path": pack, "member_ids": tuple(range(members))}],
        member_order=tuple(range(members)), shape=stack.shape[1:], valid_time=valid, requests=(request,),
        inventory=plan.inventory(members), scratch_directory=tmp_path,
        **({} if weights is None else {"member_weights": list(weights)}))
    pack.unlink()
    assert outputs["wind10:percentiles"].tolist() == list(request.percentiles)
    return outputs["wind10:percentile"]


def _assert_round_off(got, want, label):
    want = np.asarray(want, np.float64)
    assert got.dtype == np.float32 and got.shape == want.shape, label
    assert np.array_equal(np.isnan(got), np.isnan(want)), label
    finite = ~np.isnan(want)
    np.testing.assert_allclose(got[finite].astype(np.float64), want[finite], rtol=2e-7, atol=2e-6, err_msg=label)


@pytest.mark.parametrize("members", ROSTERS)
def test_rust_reducer_equals_numpy_percentile(members, tmp_path):
    renderer = _ensbatch()
    if renderer is None:
        pytest.skip("no rw_ensbatch of this tree (one with the percentile token) on this host")
    rng = np.random.default_rng(members)
    levels = PERCENTILE_LEVELS + (0.0, 100.0, 33.0)
    for case, (ties, nan) in enumerate(((False, False), (True, False), (False, True), (True, True))):
        stack = random_stack(members, rng, ties=ties, nan=nan)
        got = rust_percentiles(renderer, tmp_path / f"u{case}", stack, levels)
        with np.errstate(invalid="ignore"):
            want = np.percentile(stack.astype(np.float64), levels, axis=0)
        want[:, ~np.isfinite(stack).all(axis=0)] = np.nan
        _assert_round_off(got, want, f"{members} members, case {case}")
        # Equal declared weights are the unweighted arithmetic, word for word.
        equal = rust_percentiles(renderer, tmp_path / f"e{case}", stack, levels, weights=[2.0] * members)
        assert np.array_equal(equal.view(np.uint32), got.view(np.uint32))
        if members > 1:
            weights = rng.uniform(0.2, 3.0, members)
            weighted = rust_percentiles(renderer, tmp_path / f"w{case}", stack, levels, weights=weights)
            _assert_round_off(weighted, weighted_reference(stack, levels, weights), f"{members} weighted, case {case}")
            # Numbered another way, the same members give the same words.
            order = rng.permutation(members)
            mixed = rust_percentiles(renderer, tmp_path / f"p{case}", stack[order], levels, weights=weights[order])
            assert np.array_equal(mixed.view(np.uint32), weighted.view(np.uint32))


# ---------------------------------------------------------------- the CUDA kernel against numpy and the Rust reducer

@pytest.mark.gpu
@pytest.mark.parametrize("members", ROSTERS)
def test_cuda_kernel_equals_numpy_and_the_rust_reducer(members, tmp_path):
    cp = pytest.importorskip("cupy")
    from woof.ensemble.batch_products import prepare_product_frame
    renderer = _ensbatch()
    rng = np.random.default_rng(100 + members)
    levels = PERCENTILE_LEVELS + (0.0, 100.0, 33.0)
    request = FieldProducts("wind10", "m s-1", percentiles=levels)
    for case, (ties, nan) in enumerate(((False, False), (True, False), (False, True), (True, True))):
        stack = random_stack(members, rng, shape=(37, 41), ties=ties, nan=nan)
        for weights in (None, rng.uniform(0.2, 3.0, members) if members > 1 else None):
            frame = prepare_product_frame({"wind10": cp.asarray(stack)}, (request,), available_bytes=1 << 30,
                                          array_module=cp, member_weights=None if weights is None else list(weights))
            frame()
            got = cp.asnumpy(frame.outputs["wind10:percentile"])
            with np.errstate(invalid="ignore"):
                want = (np.percentile(stack.astype(np.float64), levels, axis=0) if weights is None
                        else weighted_reference(stack, levels, weights))
            want[:, ~np.isfinite(stack).all(axis=0)] = np.nan
            _assert_round_off(got, want, f"CUDA {members} members, case {case}, weighted {weights is not None}")
            if renderer is not None:
                rust = rust_percentiles(renderer, tmp_path / f"{case}-{weights is None}", stack, levels,
                                        weights=None if weights is None else list(weights))
                assert np.array_equal(rust.view(np.uint32), got.view(np.uint32)), \
                    f"CUDA and Rust words differ: {members} members, case {case}"


@pytest.mark.gpu
def test_family_weights_recompute_percentiles_on_the_card():
    cp = pytest.importorskip("cupy")
    from woof.ensemble.batch_products import apply_member_weights, prepare_product_frame
    rng = np.random.default_rng(7)
    stack = random_stack(8, rng, shape=(9, 11), ties=True)
    request = FieldProducts("wind10", "m s-1", percentiles=PERCENTILE_LEVELS)
    frame = prepare_product_frame({"wind10": cp.asarray(stack)}, (request,), available_bytes=1 << 28, array_module=cp)
    frame()
    weights = rng.uniform(0.5, 2.0, 8)
    apply_member_weights(frame, weights)
    _assert_round_off(cp.asnumpy(frame.outputs["wind10:percentile"]),
                      weighted_reference(stack, PERCENTILE_LEVELS, weights), "family weights")


def test_go_plan_review_takes_the_percentile_keyword(monkeypatch):
    """`woof go --products ...,percentile` is not refused at plan review: the word is the ensemble's, never the
    single-run renderer's (go_cli.unknown_render_products)."""
    from woof import go_cli, runplan
    monkeypatch.setattr(runplan, "render_catalog", lambda: {"products": [{"name": "qpf_1h"}], "group_keywords": ["all"]})
    assert go_cli.unknown_render_products("qpf_1h,percentile") == []
    assert go_cli.unknown_render_products("qpf_1h,percentil") == ["percentil"]


def test_a_new_session_carries_the_percentile_products_spec():
    """`woof go --members N --products ...,percentile` opens a new session: the spec reaches it (it once did only
    with `experimental`, so a real 8-member run drew no percentile map), and without the token nothing is passed."""
    from woof.ensemble import door

    seen = []

    class Session:
        def __init__(self, request, **kwargs):
            seen.append(kwargs)

    for spec in ("all,percentile", "composite_reflectivity,percentile", "all"):
        with door.production_run_scope({"members": 2}, output_directory="out", session_factory=Session,
                                        render_products=spec):
            pass
    assert seen[0].get("render_products") == "all,percentile"
    assert seen[1].get("render_products") == "composite_reflectivity,percentile"
    assert "render_products" not in seen[2]


def test_the_host_switch_takes_a_level_list(monkeypatch):
    """WOOF_ENSEMBLE_PERCENTILES=10,50,90 asks for those levels only; on asks for every level; a list naming a
    level the table lacks, or anything else, asks for none."""
    from woof.ensemble import production
    from woof.ensemble.batch_products import PERCENTILE_LEVELS, default_product_requests, with_percentile_products

    for value, levels in (("on", PERCENTILE_LEVELS), ("TRUE", PERCENTILE_LEVELS), ("10,50,90", (10.0, 50.0, 90.0)),
                          (" 90, 10 ", (10.0, 90.0)), ("10,33", None), ("off", None), ("", None), ("x,1", None)):
        monkeypatch.setenv(production.PERCENTILES_ENV, value)
        assert production.percentile_levels() == (tuple(levels) if levels else None), value
        assert production.products_percentile("all") is (levels is not None), value
    monkeypatch.setenv(production.PERCENTILES_ENV, "10,50,90")
    requests = with_percentile_products(default_product_requests(("wind10", "gust", "refl"))[0],
                                        levels=production.percentile_levels())
    assert {r.field: tuple(r.percentiles) for r in requests if r.percentiles} == {
        "wind10": (10.0, 50.0, 90.0), "gust": (10.0, 50.0, 90.0)}

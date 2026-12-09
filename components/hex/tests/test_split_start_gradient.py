# SPDX-License-Identifier: Apache-2.0
"""dJ/d(start field) is the same on one card and on a split, read by one rule (woof.hex.ad.start_gradient).

A one-card plan starts after the forecast has built the physics' copies of the start state (theta_m, exner, rho,
pressure_p, scalars, ...) and its start cell winds from u; a rank plan builds them inside step 1. So one card leaves
part of dJ/d(start field) on those copies and on the start cell winds, a split leaves all of it on the field's own
allocation. The gradient of the start field is every copy summed and, on one card, R^T of the start cell winds folded
into dJ/du. Read any other way (the field's own allocation alone) the two disagree although both reverses are right:
on the 5,548-cell 30 km row the edge wind read 2.8 to 21.7 times off, theta_m 87 to 168 times, exner 54 to 265 times.

The CPU tests hold the rule on made-up plans. The last test reads a real one-card and two-rank window
(HEX_SPLIT_GRAD_CASE: a case.json naming the plans and the dumps of tools/split-grad or the seam-wind example's
--dump-start) and needs every start field equal within 1e-6 relative."""
from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex import ad_doors as D
from woof.hex.ad import start_gradient as SG
from woof.hex.ad import startwinds as W

import test_ad_start_winds as SW


def _u_field():
    return {"name": "u", "copies": [(1, 0)], "copy_shapes": [[SW.NL, SW.NE]], "shape": [SW.NL, SW.NE - 1]}


def _window(tmp_path):
    rng = np.random.default_rng(7)
    win = tmp_path / "window"
    win.mkdir()
    gu = rng.standard_normal((SW.NL, SW.NE)).astype(np.float32)
    gu.tofile(win / "grad-1.f32")
    flat = np.zeros(16 + 2 * SW.NL * (SW.NC - 1), np.float32)
    flat[16:] = rng.standard_normal(flat.size - 16).astype(np.float32)
    flat.tofile(win / "grad-20.f32")
    return win, gu


def _ctx(tmp_path, monkeypatch, split=None):
    monkeypatch.setenv(D.OBJECTIVES_ENV, str(tmp_path / "kept" / "objectives"))
    u = _u_field()
    fmap = SimpleNamespace(fields={"u": {}}, doc={"plan_sha256": "cd" * 32}, resolve=lambda table, n: u)
    table = {"sensitivity_inputs": ["u"], "fields": {"u": {"field": "u"}}}
    ctx = SimpleNamespace(fmap=fmap, table=table, plan=tmp_path, split=split, out=tmp_path / "out")
    ctx.gather_rank_grads = lambda win, fields: {"rule": "test: already one-card allocations"}
    return ctx


def test_keep_gradient_folds_the_start_cell_winds_into_u_on_one_card(tmp_path, monkeypatch):
    """--keep-gradient wrote one card's dJ/du without R^T of the start cell winds, so a one-card and a split run of
    the same plan wrote different u.npy (the sensitivity door folded it, keep-gradient did not)."""
    SW._plan(tmp_path)
    win, gu = _window(tmp_path)
    said = D.keep_gradient_fields(_ctx(tmp_path, monkeypatch), win, [_u_field()])
    got = np.load(tmp_path / "out" / "gradient" / "u.npy")
    want = gu[:, :SW.NE - 1].astype(np.float64) + W.term(W.plan_info(tmp_path), tmp_path, win, SW.NE - 1)
    assert np.allclose(got, want, rtol=1e-12, atol=1e-12)
    assert said["u"]["start_cell_winds"] == "folded"


def test_a_split_window_carries_the_term_itself(tmp_path, monkeypatch):
    SW._plan(tmp_path)
    win, gu = _window(tmp_path)
    said = D.keep_gradient_fields(_ctx(tmp_path, monkeypatch, split={"ranks": 2}), win, [_u_field()])
    assert np.array_equal(np.load(tmp_path / "out" / "gradient" / "u.npy"), gu[:, :SW.NE - 1].astype(np.float64))
    assert said["u"]["start_cell_winds"].startswith("split")


def test_every_copy_is_summed_on_the_mesh(tmp_path):
    """A field held by two byte-equal copies (the dycore's, with the regional padding column, and the physics')."""
    win = tmp_path / "w"
    win.mkdir()
    a = np.arange(2 * 7, dtype=np.float32).reshape(2, 7)
    b = np.full((2, 6), 0.5, np.float32)
    a.tofile(win / "grad-3.f32")
    np.concatenate([np.zeros(4, np.float32), b.ravel()]).tofile(win / "grad-9.f32")   # the copy 16 bytes in
    f = {"name": "theta_m", "copies": [(3, 0), (9, 16)], "copy_shapes": [[2, 7], [2, 6]], "shape": [2, 6]}
    assert np.array_equal(SG.sum_copies(win, f), a[:, :6].astype(np.float64) + 0.5)
    assert np.array_equal(D._sum_copies(win, f), SG.sum_copies(win, f))


def test_fields_of_a_plan_name_every_copy(tmp_path):
    (tmp_path / "alloc-map.json").write_text(json.dumps({"fields": {
        "exner": {"allocation": 58, "shape": [2, 7], "copies": [301], "copy_shapes": {"301": [2, 6]}},
        "normal_velocity": {"allocation": 62, "shape": [2, 17], "copies": []},
        "vertical_velocity": {"allocation": 63, "shape": [3, 7], "copies": [335]}}}))
    got = {f["name"]: f for f in SG.fields_of_plan(tmp_path, ncells=6, nedges=16)}
    assert got["exner"]["copies"] == [(58, 0), (301, 0)] and got["exner"]["shape"] == [2, 6]
    assert got["exner"]["copy_shapes"] == [[2, 7], [2, 6]]
    assert got["normal_velocity"]["shape"] == [2, 16] and got["vertical_velocity"]["copy_shapes"] == [[3, 7], [3, 7]]


CASE = os.environ.get("HEX_SPLIT_GRAD_CASE")


@pytest.mark.skipif(not CASE, reason="HEX_SPLIT_GRAD_CASE names no real one-card and two-rank window")
def test_two_rank_start_gradient_equals_one_rank_on_every_start_field():
    case = json.loads(Path(CASE).read_text())
    rep = SG.compare(Path(case["one_plan"]), Path(case["one"]), case["rank_prefix"], [Path(p) for p in case["two"]])
    off = {n: r["rel"] for n, r in rep["fields"].items() if not r["rel"] <= 1e-6}
    assert rep["fields"] and not off, off

# SPDX-License-Identifier: Apache-2.0
"""The gfs_v17 doors' verdict on toy windows (CPU): the centred ladder judged by the engine's house Taylor test, the
dot in single-precision roundings, and four outcomes (PASS, AGREES TO FIRST ORDER, FAIL, NOT JUDGEABLE).

Each toy is a small smooth map of the window state with an exact tangent and adjoint, driven through the doors' own
check code (woof.hex.ad.gfs_v17_door) with the card-side pieces replaced.

THE BREAKAGE THIS PREVENTS: adjoint-test printed PASS with Taylor ratios near 1.006 and remainder orders near 1 (a
derivative off by a steady fraction; 120 km, 1 Dec 2026); sensitivity printed FAIL where its forward difference was
not steady (dJ/h 0.1802, 0.1955, 0.1928, 0.2275): the check could not judge and said FAIL; the dot was held to 2e-5
relative (168 single-precision roundings) where the hrrrv5 doors hold 4. And the other way: on a binary32 window
state a right derivative reads first-order agreement at best (the remainder meets the noise floor within about a
decade), and the door withheld it exactly like a wrong one.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from woof.hex.ad import gfs_v17_door as g

NZ, NC, NE = 3, 6, 9
S = 300.0
A, B, C = 1e-3, 0.2, 0.05     # curvature of theta, of the wind, coupling of vapour to theta


@pytest.fixture(autouse=True)
def _the_named_route(monkeypatch):
    """These are tests of the route a command names: a leased card smaller than the default example moves none of them
    to the 120 km window (tests/test_ad_small_card.py), whose start is a download."""
    monkeypatch.setattr("woof.hex.ad_doors.small_card_window", lambda args, door: False)


def _x0():
    rng = np.random.default_rng(5)
    rho = 0.8 + 0.4 * rng.random((NZ, NC))
    return {"rho": rho, "rho_theta": rho * (290.0 + 20.0 * rng.random((NZ, NC))),
            "rho_u": rng.standard_normal((NZ, NE)), "rho_w": 0.1 * rng.standard_normal((NZ + 1, NC)),
            "scalars": (1e-3 + 1e-2 * rng.random((NZ, NC)))[None]}


def _f32(a):
    return np.asarray(a, np.float32).astype(np.float64)


class Toy:
    """x_N = F(x0): theta gains a quadratic term, the wind a sine, vapour grows with theta; rho and w are carried.
    ``steady`` scales the theta part of the tangent and the adjoint alike (a derivative off by a steady fraction, the
    dot unchanged); ``ad_w`` scales the adjoint of w alone (a transpose fault the bump never reaches); ``switch``
    adds a term of the start that flips sign at every small change (a forward that is not smooth)."""

    def __init__(self, steady=0.0, ad_w=0.0, tl_only=0.0, switch=0.0, f32=False):
        self.steady, self.ad_w, self.tl_only, self.switch, self.f32 = steady, ad_w, tl_only, switch, f32

    def forward(self, x):
        rt, s = x["rho_theta"], x["scalars"]
        out = {"rho": x["rho"].copy(), "rho_w": x["rho_w"].copy(),
               "rho_theta": rt + A * rt * rt / S, "rho_u": x["rho_u"] + B * np.sin(x["rho_u"]),
               "scalars": s * (1.0 + C * rt / S)[None]}
        if self.switch:
            out["rho_theta"] = out["rho_theta"] + self.switch * x["rho"] * np.sign(np.sin(1e7 * rt))
        if self.f32:   # a binary32 window state: every word of the end state is rounded
            out = {k: _f32(v) for k, v in out.items()}
        return out

    def tangent(self, x, d):
        rt, s = x["rho_theta"], x["scalars"]
        k = (1.0 + self.steady) * (1.0 + self.tl_only)
        return {"rho": d["rho"].copy(), "rho_w": d["rho_w"].copy(),
                "rho_theta": k * d["rho_theta"] * (1.0 + 2.0 * A * rt / S),
                "rho_u": d["rho_u"] * (1.0 + B * np.cos(x["rho_u"])),
                "scalars": d["scalars"] * (1.0 + C * rt / S)[None] + s * (C * d["rho_theta"] / S)[None]}

    def adjoint(self, x, w):
        rt, s = x["rho_theta"], x["scalars"]
        k = 1.0 + self.steady
        return {"rho": w["rho"].copy(), "rho_w": w["rho_w"] * (1.0 + self.ad_w),
                "rho_theta": k * w["rho_theta"] * (1.0 + 2.0 * A * rt / S) + np.sum(w["scalars"] * s, axis=0) * C / S,
                "rho_u": w["rho_u"] * (1.0 + B * np.cos(x["rho_u"])),
                "scalars": w["scalars"] * (1.0 + C * rt / S)[None]}


class FakeRun:
    """What the doors' check code reads of a Run, over a toy map instead of the window on a card."""

    def __init__(self, toy, door, out: Path):
        self.toy, self.door, self.out = toy, door, out
        self.x0 = {k: _f32(v) for k, v in _x0().items()} if toy.f32 else _x0()
        self.precision = "f32" if toy.f32 else "f64"
        self.check_precision = "f32"   # the door word's default: the comparison forwards are the window's own
        self.levels, self.steps, self.dt, self.column = NZ, 2, 720.0, None
        self.mesh = {"mesh": "toy"}
        self.geometry = {}
        self.case = {"start_time": datetime(2024, 5, 21)}
        self.receipts = []
        self.forwards = 0

    def forward(self):
        self.xN = self.toy.forward(self.x0)
        return self.xN

    def check_base(self, jf, j0, xN, **kw):
        return j0, xN

    def start_of(self, d, h):
        x = g.axpy(self.x0, h, d)
        return {k: _f32(v) for k, v in x.items()} if self.toy.f32 else x

    def nudged(self, d, h):
        self.forwards += 1
        return self.toy.forward(self.start_of(d, h))

    def tangent(self, d):
        return self.toy.tangent(self.x0, {k: np.asarray(v, np.float64) for k, v in d.items()})

    def adjoint(self, seed):
        return self.toy.adjoint(self.x0, {k: np.asarray(v, np.float64) for k, v in seed.items()})

    def receipt(self, extra):
        self.receipts.append(json.loads(json.dumps(extra, default=str)))
        return self.out / "receipt.json"


def _bump(run, args):
    d = {k: np.zeros(np.shape(v)) for k, v in run.x0.items()}
    th = np.exp(-0.5 * ((np.arange(NC) - 2.0) / 1.5) ** 2)[None, :] * np.exp(-0.5 * np.arange(NZ))[:, None]
    d["rho_theta"] = run.x0["rho"] * th
    return d, {"field": "theta_m (rho held)", "toy": True}


@pytest.fixture
def toy_door(monkeypatch, tmp_path):
    from woof.hex import ad_doors as D
    monkeypatch.setattr(g, "region_weights", lambda run, args, door: (np.ones(NC), "toy region", [0, 1]))
    monkeypatch.setattr(g, "direction_bump", _bump)
    monkeypatch.setattr(D, "write_mesh_fields", lambda path, fields, attrs, coords=None: Path(path).write_bytes(b"nc"))
    monkeypatch.setattr(D, "mesh_coordinates", lambda geometry: None)

    def make(door, **toy):
        return FakeRun(Toy(**toy), door, tmp_path)
    return make


def _args(**kw):
    base = {"metric": None, "seed": None, "dot_directions": 2, "taylor": None, "no_map": True, "map_level": None,
            "proof": False, "dot_fields": False}
    base.update(kw)
    return argparse.Namespace(**base)


def test_a_right_derivative_of_a_smooth_window_passes_on_a_second_order_remainder(toy_door, capsys):
    r = toy_door("adjoint-test")
    assert g._adjoint_test(r, _args()) == 0
    out = capsys.readouterr().out
    assert "gfs_v17 check PASS" in out and "remainder slope >= 1.8" in out
    check = r.receipts[-1]["check"]
    assert check["verdict"] == "PASS" and check["taylor"]["outcome"] == "taylor"
    sizes = [row["h"] for row in check["taylor"]["rows"]]
    assert len(sizes) >= 8 and sizes[0] / sizes[-1] >= 1e4 - 1e-6     # the house span: 8 sizes over 4 decades
    assert r.forwards == 2 * len(sizes)                                  # centred: x0 + h d and x0 - h d


def test_adjoint_test_never_prints_pass_on_a_first_order_remainder(toy_door, capsys):
    """The 120 km adjoint-test's case: ratios near 1.006 at every size, remainder orders near 1. The old one-sided
    check called that first-order agreement within its 1 % band and printed PASS. It is never PASS: inside the bar
    it is AGREES TO FIRST ORDER with the steady fraction stated, --proof keeps it a FAIL, and outside the bar it is
    a FAIL either way."""
    r = toy_door("adjoint-test", steady=0.006)
    code = g._adjoint_test(r, _args())
    out = capsys.readouterr().out
    assert "gfs_v17 check PASS" not in out and "gfs_v17 check FAIL" not in out
    assert code == 0 and "gfs_v17 check AGREES TO FIRST ORDER" in out and "steady" in out
    check = r.receipts[-1]["check"]
    assert check["verdict"] == "AGREES TO FIRST ORDER" and check["pass"] is False and check["offered"] is True
    assert check["parts"]["dot"] == "PASS"                 # the transpose is right: only the derivative is off
    agree = check["taylor"]["agreement"]
    assert agree["sizes"] >= 3 and 0.004 < agree["worst"] < 0.008 and agree["steady_fraction"] is True
    # the exact path: --proof offers a result only on PASS
    r = toy_door("adjoint-test", steady=0.006)
    code = g._adjoint_test(r, _args(proof=True))
    out = capsys.readouterr().out
    check = r.receipts[-1]["check"]
    assert code == 3 and "gfs_v17 check FAIL" in out and "AGREES" not in out
    assert check["taylor"]["verdict"] == "FAIL" and "steady fraction" in check["taylor"]["reason"]
    assert check["offered"] is False
    # a steady fraction outside the bar is a wrong derivative whatever the word
    r = toy_door("adjoint-test", steady=0.03)
    code = g._adjoint_test(r, _args())
    out = capsys.readouterr().out
    assert code == 3 and "gfs_v17 check FAIL" in out and "AGREES" not in out
    assert r.receipts[-1]["check"]["offered"] is False


class CoupledToy(Toy):
    """Smooth 5-field coupled toy where theta_m at window end depends nonlinearly on rho_theta, rho, rho_u, rho_w,
    and vapour (scalars[0]), so every exported sensitivity field is nonzero, smooth, and resolved above f32 noise."""

    def forward(self, x):
        out = super().forward(x)
        u_c = x["rho_u"][:, :NC]
        w_c = x["rho_w"][:NZ, :]
        qv = x["scalars"][0]
        # Smooth linear + quadratic coupling into rho_theta from u, w, and qv (resolved above tiny-grid f32 noise floor).
        couple = 40.0 * u_c + 0.1 * u_c * u_c + 400.0 * w_c + 1.0 * w_c * w_c + 8000.0 * qv + 500.0 * qv * qv
        rt = out["rho_theta"] + couple
        if self.f32:
            rt = _f32(rt)
        out["rho_theta"] = rt
        return out

    def tangent(self, x, d):
        tl = super().tangent(x, d)
        u_c, du_c = x["rho_u"][:, :NC], d["rho_u"][:, :NC]
        w_c, dw_c = x["rho_w"][:NZ, :], d["rho_w"][:NZ, :]
        qv, dqv = x["scalars"][0], d["scalars"][0]
        tl["rho_theta"] = (tl["rho_theta"]
                           + (40.0 + 0.2 * u_c) * du_c
                           + (400.0 + 2.0 * w_c) * dw_c
                           + (8000.0 + 1000.0 * qv) * dqv)
        return tl

    def adjoint(self, x, w):
        ad = super().adjoint(x, w)
        wrt = w["rho_theta"]
        u_c = x["rho_u"][:, :NC]
        w_c = x["rho_w"][:NZ, :]
        qv = x["scalars"][0]
        ad["rho_u"] = ad["rho_u"].copy()
        ad["rho_u"][:, :NC] += (40.0 + 0.2 * u_c) * wrt
        ad["rho_w"] = ad["rho_w"].copy()
        ad["rho_w"][:NZ, :] += (400.0 + 2.0 * w_c) * wrt
        ad["scalars"] = ad["scalars"].copy()
        ad["scalars"][0] += (8000.0 + 1000.0 * qv) * wrt
        return ad


def test_a_right_derivative_on_a_binary32_state_agrees_and_is_offered(toy_door, capsys, tmp_path):
    """The 120 km window's own case: the state is binary32, so the remainder of a RIGHT derivative meets the noise
    floor within about a decade and no two-decade second-order range exists above it. That read NOT JUDGEABLE and
    the gradient was withheld exactly like a wrong one. It is offered as AGREES TO FIRST ORDER with its measured
    ratios; --proof keeps the old outcome."""
    r = FakeRun(CoupledToy(f32=True), "sensitivity", tmp_path)
    code = g._sensitivity(r, _args())
    out = capsys.readouterr().out
    check = r.receipts[-1]["check"]
    assert check["taylor"]["outcome"] == "first-order"          # the house test: no Taylor range above the floor
    assert code == 0 and "gfs_v17 check AGREES TO FIRST ORDER" in out and "gfs_v17 check PASS" not in out
    assert "noise floor" in check["taylor"]["reason"] and "--proof" in out
    assert (tmp_path / "sensitivity.nc").is_file() and not (tmp_path / "sensitivity.NOT-JUDGEABLE.nc").exists()
    assert check["pass"] is False and check["offered"] is True and r.receipts[-1]["exit"] == 0
    assert sorted(r.receipts[-1]["outputs"]["offered"]) == [
        "dJ_dqv", "dJ_drho", "dJ_drho_u", "dJ_drho_w", "dJ_dtheta_m"]
    agree = check["taylor"]["agreement"]
    assert agree["worst"] <= 1e-2 and agree["sizes"] >= 3 and agree["steady_fraction"] is False
    (tmp_path / "sensitivity.nc").unlink()
    r = FakeRun(CoupledToy(f32=True), "sensitivity", tmp_path)
    code = g._sensitivity(r, _args(proof=True))
    out = capsys.readouterr().out
    assert code == 4 and "gfs_v17 check NOT JUDGEABLE" in out and "not offered" in out and "AGREES" not in out
    assert (tmp_path / "sensitivity.NOT-JUDGEABLE.nc").is_file() and not (tmp_path / "sensitivity.nc").exists()
    assert r.receipts[-1]["check"]["offered"] is False


def test_a_binary32_state_does_not_excuse_a_derivative_outside_the_bar(toy_door, capsys, tmp_path):
    """On the same binary32 toy a gradient 3 % off is a FAIL and is withheld, with or without --proof."""
    for proof in (False, True):
        r = FakeRun(CoupledToy(f32=True, steady=0.03), "sensitivity", tmp_path)
        code = g._sensitivity(r, _args(proof=proof))
        out = capsys.readouterr().out
        assert code in (3, 4) and "gfs_v17 check AGREES" not in out and "gfs_v17 check PASS" not in out
        assert not (tmp_path / "sensitivity.nc").exists() and r.receipts[-1]["check"]["offered"] is False
        for f in tmp_path.glob("sensitivity.*.nc"):
            f.unlink()


def test_a_withheld_map_renames_only_the_map_this_run_rendered(toy_door, capsys, tmp_path, monkeypatch):
    """The door's map is rendered in a folder of its own and only the PNGs it rendered are listed and withheld.
    THE BREAKAGE THIS PREVENTS: on a check that did not pass, the door renamed every map-*/**/*.png under its output
    folder: an earlier run's map and a map another writer made in the same folder while this one rendered became
    NAME.NOT-JUDGEABLE.png / NAME.FAILED-CHECK.png and were listed in this run's receipt."""
    from woof.hex import ad_doors as D
    maps_dir = tmp_path / "map-dJ_dtheta_m"
    maps_dir.mkdir()
    earlier = maps_dir / "earlier.FAILED-CHECK.png"
    earlier.write_bytes(b"earlier run")
    foreign = maps_dir / "foreign.png"

    def renderer(out, geometry, values, *, variable, title, units, valid):
        images = Path(out) / f"map-{variable}"
        images.mkdir(parents=True, exist_ok=True)
        (images / f"{variable}.png").write_bytes(b"this run")
        foreign.write_bytes(b"another writer")               # appears in the door's map folder while this one draws
        (Path(out) / f"{variable}.render.json").write_text(json.dumps({"out_dir": str(images)}))
        return {"variable": variable, "images": sorted(str(p) for p in images.rglob("*.png")),
                "render_receipt": str(Path(out) / f"{variable}.render.json")}

    monkeypatch.setattr(D, "render_cell_map", renderer)
    r = toy_door("sensitivity", switch=1.0)
    assert g._sensitivity(r, _args(no_map=False)) == 4
    capsys.readouterr()
    assert foreign.read_bytes() == b"another writer" and not (maps_dir / "foreign.NOT-JUDGEABLE.png").exists()
    assert earlier.read_bytes() == b"earlier run"
    assert (maps_dir / "dJ_dtheta_m.NOT-JUDGEABLE.png").read_bytes() == b"this run"
    assert not (maps_dir / "dJ_dtheta_m.png").exists()
    outputs = r.receipts[-1]["outputs"]
    assert outputs["map_files"] == [str(maps_dir / "dJ_dtheta_m.NOT-JUDGEABLE.png")]
    assert outputs["map"]["images"] == [str((maps_dir / "dJ_dtheta_m.png").resolve())]
    assert json.loads((tmp_path / "dJ_dtheta_m.render.json").read_text())["out_dir"] == str(maps_dir)
    assert not list(tmp_path.glob(".map-render-*"))


def test_a_forward_that_is_not_smooth_is_not_judgeable_and_not_offered(toy_door, capsys, tmp_path):
    """The 120 km sensitivity's case: the forward difference itself is not steady over the sizes. The old check
    printed FAIL for it; the house test says it cannot judge, and the door does not offer the gradient."""
    from woof.hex.ad import gfs_v17_verdict as V
    r = toy_door("sensitivity", switch=1.0)
    code = g._sensitivity(r, _args())
    out = capsys.readouterr().out
    assert code == 4 and "gfs_v17 check NOT JUDGEABLE" in out and "not offered" in out
    assert "gfs_v17 check PASS" not in out and "gfs_v17 check FAIL" not in out
    assert (tmp_path / "sensitivity.NOT-JUDGEABLE.nc").is_file()
    check, outputs = r.receipts[-1]["check"], r.receipts[-1]["outputs"]
    assert "dJ_dtheta_m" in outputs["withheld"] and "dJ_dtheta_m" in outputs["fields"] and not check["offered"]
    assert outputs["sensitivity"].endswith("sensitivity.NOT-JUDGEABLE.nc")
    assert all(check["fields"][f]["verdict"] in V.OFFERED for f in outputs["offered"])     # each by its own check
    assert (tmp_path / "sensitivity.nc").exists() is bool(outputs["offered"])
    assert check["verdict"] == "NOT JUDGEABLE" and check["taylor"]["outcome"] == "not-judgeable"
    assert r.receipts[-1]["exit"] == 4


def test_a_right_sensitivity_passes_and_keeps_its_name(toy_door, capsys, tmp_path):
    """Default checks secondary fields at two resolved sizes (overall AGREES TO FIRST ORDER, all 5 fields offered);
    --check-all and --proof run full ladders on all 5 fields and earn PASS."""
    r = FakeRun(CoupledToy(), "sensitivity", tmp_path)
    assert g._sensitivity(r, _args()) == 0
    assert "gfs_v17 check AGREES TO FIRST ORDER" in capsys.readouterr().out
    assert (tmp_path / "sensitivity.nc").is_file()
    assert sorted(r.receipts[-1]["outputs"]["offered"]) == [
        "dJ_dqv", "dJ_drho", "dJ_drho_u", "dJ_drho_w", "dJ_dtheta_m"]
    (tmp_path / "sensitivity.nc").unlink()
    r = FakeRun(CoupledToy(), "sensitivity", tmp_path)
    assert g._sensitivity(r, _args(check_all=True)) == 0
    assert "gfs_v17 check PASS" in capsys.readouterr().out
    assert (tmp_path / "sensitivity.nc").is_file()


def test_the_dot_is_judged_in_single_precision_roundings(toy_door, capsys):
    """A transpose fault in w that the bump never reaches: the whole-state dot reads about 2e-6 relative, under the
    old 2e-5 bar and over 4 single-precision roundings (4.8e-7)."""
    r = toy_door("adjoint-test", ad_w=1e-5)
    code = g._adjoint_test(r, _args())
    out = capsys.readouterr().out
    assert code == 3 and "gfs_v17 check FAIL" in out and "roundings" in out
    check = r.receipts[-1]["check"]
    worst = max(x["rel"] for x in check["whole_state_transpose"]["directions"])
    assert 4.8e-7 < worst < 2e-5
    assert check["taylor"]["verdict"] == "PASS" and check["parts"]["dot"] == "FAIL"


def test_a_squares_pair_that_cannot_be_judged_is_named_not_over_the_bar(toy_door, capsys, monkeypatch):
    """A squares pair whose two sides are both exactly 0 is NOT JUDGEABLE (the door's _grade_pair), and so is the
    direction. THE BREAKAGE THIS PREVENTS: the adjoint-test line still said "(over the bar)" for it, which reads as a
    failed transpose; it now names the pair. A real failure still says "(over the bar)"."""
    real = g.whole_state_transpose

    def one_unjudged(*a, **k):
        doc = real(*a, **k)
        doc["squares"]["rho_w"] = {**doc["squares"]["rho_w"], "lhs": 0.0, "rhs": 0.0, "roundings": 0.0,
                                   "pass": False, "verdict": g.V.NOT_JUDGEABLE}
        doc["squares_pass"], doc["squares_verdict"] = False, g.V.NOT_JUDGEABLE
        doc["verdict"], doc["pass"] = g.V.NOT_JUDGEABLE, False
        return doc

    monkeypatch.setattr(g, "whole_state_transpose", one_unjudged)
    r = toy_door("adjoint-test")
    g._adjoint_test(r, _args(dot_directions=1))
    line = [s for s in capsys.readouterr().out.splitlines() if "squares pairs worst" in s][-1]
    assert "(NOT JUDGEABLE: rho_w)" in line and "(over the bar)" not in line
    assert r.receipts[-1]["check"]["parts"]["dot"] == g.V.NOT_JUDGEABLE
    monkeypatch.setattr(g, "whole_state_transpose", real)
    r = toy_door("adjoint-test", ad_w=1e-6)
    g._adjoint_test(r, _args(dot_directions=1))
    line = [s for s in capsys.readouterr().out.splitlines() if "squares pairs worst" in s][-1]
    assert "(over the bar)" in line and "NOT JUDGEABLE" not in line.split("squares pairs worst")[1].split(";")[0]


def test_one_field_of_the_adjoint_off_by_one_part_in_a_million_fails_its_squares_pair(toy_door, capsys):
    """The adjoint carries the weight of w back one part in a million too large. The random pair reads it under the
    bar (w is one field of five) and so does a single squares pair with every field at the same share, where w is a
    fifth; the door's default (one squares pair a field, --dot-fields or not) reads it whole on w's own pair, over
    the bar."""
    for words in ({}, {"dot_fields": True}):
        r = toy_door("adjoint-test", ad_w=1e-6)
        assert g._adjoint_test(r, _args(dot_directions=1, **words)) == 3
        assert sorted(r.receipts[-1]["check"]["whole_state_transpose"]["directions"][0]["squares"]) == [
            "rho", "rho_theta", "rho_u", "rho_w", "scalars"]
    capsys.readouterr()
    r = toy_door("adjoint-test", ad_w=1e-6)
    code = g._adjoint_test(r, _args(dot_directions=1))
    out = capsys.readouterr().out
    check = r.receipts[-1]["check"]
    one = check["whole_state_transpose"]["directions"][0]
    assert abs(one["roundings"]) < 4.0 and one["exact"]                  # the random pair alone would have passed
    assert 4.0 < abs(one["squares"]["rho_w"]["roundings"]) < 20.0 and not one["squares"]["rho_w"]["pass"]
    assert all(q["pass"] for k, q in one["squares"].items() if k != "rho_w")
    assert code == 3 and check["parts"]["dot"] == "FAIL" and "squares pairs worst" in out and "(over the bar)" in out
    # the single equal-share pair (no door word gives it any more): every field a fifth, so it reads a fifth of the
    # fault and would have passed it
    r = toy_door("adjoint-test", ad_w=1e-6)
    xN = r.forward()
    d2, w2 = g.random_pair(r.x0, xN, 1)
    single = g.whole_state_transpose(r, d2, w2, xN, 4.0, by_field=False)["squares"]
    assert list(single) == ["every end field"] and abs(single["every end field"]["lhs"] - 5.0) < 1e-9
    assert 1.0 < abs(single["every end field"]["roundings"]) < 4.0 and single["every end field"]["pass"]
    assert abs(single["every end field"]["one_field_fault_read_from"] - 5 * 4 * 2.0 ** -23) < 1e-12
    capsys.readouterr()
    # the right adjoint: every field and species pair at rounding, no third whole-state tangent run
    r = toy_door("adjoint-test")
    tangents, adjoints = [], []
    run_tangent, run_adjoint = r.tangent, r.adjoint
    r.tangent = lambda d: (tangents.append(1), run_tangent(d))[1]
    r.adjoint = lambda w: (adjoints.append(1), run_adjoint(w))[1]
    assert g._adjoint_test(r, _args(dot_directions=1)) == 0
    one = r.receipts[-1]["check"]["whole_state_transpose"]["directions"][0]
    assert all(abs(q["roundings"]) < 0.01 for q in one["squares"].values()) and one["tangent_linearity"] is None
    assert all(q["pass"] and abs(q["roundings"]) < 0.01 for q in one["end_species"].values())
    assert all(q["pass"] and abs(q["roundings"]) < 0.01 for q in one["start_species"].values())
    # bump + zero + whole-state + 1 start-species TL; bump + zero + random + 4 non-scalar + 1 end-species AD
    assert len(tangents) == 3 + len(one["start_species"]) and len(adjoints) == 3 + 4 + len(one["end_species"])
    r = toy_door("adjoint-test")
    assert g._adjoint_test(r, _args(dot_directions=1, proof=True)) == 0          # the exact path: a pair a field
    assert sorted(r.receipts[-1]["check"]["whole_state_transpose"]["directions"][0]["squares"]) == [
        "rho", "rho_theta", "rho_u", "rho_w", "scalars"]


def test_dot_redraw_on_the_gfs_v17_window_needs_eight_directions_and_no_proof():
    """--dot-redraw is read by the gfs_v17 window: with fewer directions than the judge needs, or with --proof (which
    holds every random pair to the bar), it is refused by name before anything runs."""
    with pytest.raises(g.GfsV17DoorError, match="--dot-directions 8 or more"):
        g.refuse_words(argparse.Namespace(dot_redraw=True), "adjoint-test")
    with pytest.raises(g.GfsV17DoorError, match="--dot-directions 8 or more"):
        g.refuse_words(argparse.Namespace(dot_redraw=True, dot_directions=7), "adjoint-test")
    with pytest.raises(g.GfsV17DoorError, match="--proof"):
        g.refuse_words(argparse.Namespace(dot_redraw=True, dot_directions=8, proof=True), "adjoint-test")
    g.refuse_words(argparse.Namespace(dot_redraw=True, dot_directions=8), "adjoint-test")
    g.refuse_words(argparse.Namespace(dot_redraw=False), "adjoint-test")


def test_dot_fields_is_a_word_of_the_gfs_v17_window_only():
    from woof.hex import ad_doors as D
    args = argparse.Namespace(suite="hrrrv5", ad_backend="plan", reverse=None, proof=False, dot_fields=True)
    with pytest.raises(D.AdDoorError, match="--dot-fields"):
        D.gfs_v17_window(args, "adjoint-test")


class RoundedTangent:
    """A tangent that is right but carries rounding of its own, as a binary32 sweep does: every word is off by a
    relative ``noise`` that changes with the direction's size, so the tangent of 3 d over 3 is not the tangent of d.
    The adjoint is exact. On a random pair, whose terms cancel, the two sides then differ by about ``noise``; on a
    sum of squares the same rounding averages out."""

    def __init__(self, run, noise, bias=0.0):
        self.run, self.noise, self.bias, self.inner = run, noise, bias, run.tangent

    def __call__(self, d):
        out = self.inner(d)
        if not np.any(d["rho_u"]):       # the bump and the zero direction: left exact
            return out
        key = int(abs(float(sum(np.sum(np.abs(v)) for v in d.values()))) * 1e9) % (2 ** 32)
        rng = np.random.default_rng(key)
        return {k: v * (1.0 + self.bias + self.noise * rng.standard_normal(np.shape(v))) for k, v in out.items()}


def test_a_random_pair_inside_the_tangents_own_rounding_is_said_so_and_proof_still_holds_it(toy_door, capsys,
                                                                                         monkeypatch):
    """The window's case of 2 Dec 2026: the tangent's rounding on the random pair is far over four roundings of the
    dot, the transpose holds. The squares pairs pass, the random pair is read against the tangent's linearity
    residual and said to be its rounding; --proof holds the random pair to the bar as before; and a tangent that is
    off by more than its rounding explains (one part in a thousand, every word) fails the squares pairs."""
    import sys
    me = sys.modules[__name__]           # the toy's own sizes, widened so the squares pairs average the rounding
    monkeypatch.setattr(me, "NC", 600)
    monkeypatch.setattr(me, "NE", 900)
    r = toy_door("adjoint-test")
    r.tangent = RoundedTangent(r, 3e-6)
    code = g._adjoint_test(r, _args(dot_directions=1))
    out = capsys.readouterr().out
    check = r.receipts[-1]["check"]
    one = check["whole_state_transpose"]["directions"][0]
    assert not one["exact"] and abs(one["roundings"]) > 4.0
    lin = one["tangent_linearity"]
    assert lin["consistent"] and lin["gap_over_floor"] <= g.RANDOM_PAIR_FLOORS and lin["floor_roundings"] > 4.0
    assert one["squares_pass"] and one["pass"] and check["parts"]["dot"] == "PASS"
    assert "the tangent's rounding, not resolved to the bar" in out and "linearity residual" in out
    assert code == 0 and check["verdict"] == "PASS"
    # --proof: the exact path keeps the bar on the random pair
    r = toy_door("adjoint-test")
    r.tangent = RoundedTangent(r, 3e-6)
    assert g._adjoint_test(r, _args(dot_directions=1, proof=True)) == 3
    check = r.receipts[-1]["check"]
    assert check["parts"]["dot"] == "FAIL" and check["whole_state_transpose"]["directions"][0]["tangent_linearity"] is None
    assert "--proof holds the random pair to it" in capsys.readouterr().out
    # a tangent one part in a thousand too large in every word is not rounding: the squares pairs read it
    r = toy_door("adjoint-test")
    r.tangent = RoundedTangent(r, 3e-6, bias=1e-3)
    assert g._adjoint_test(r, _args(dot_directions=1)) == 3
    check = r.receipts[-1]["check"]
    assert check["parts"]["dot"] == "FAIL" and not check["whole_state_transpose"]["squares_pass"]


class RoundedAdjoint:
    """An adjoint whose every word is off by a relative ``noise`` that changes with the weight's size: a transpose
    error that does not keep its reading when the pair is resized (rounding redraws like this; so does an error in a
    part that is not linear in its input)."""

    def __init__(self, run, noise):
        self.run, self.noise, self.inner = run, noise, run.adjoint

    def __call__(self, w):
        out = self.inner(w)
        if not np.any(w["rho_u"]):       # the measure's seed and the zero weight: left exact
            return out
        key = int(abs(float(sum(np.sum(np.abs(v)) for v in w.values()))) * 1e9) % (2 ** 32)
        rng = np.random.default_rng(key)
        return {k: v * (1.0 + self.noise * rng.standard_normal(np.shape(v))) for k, v in out.items()}


def test_dot_redraw_is_a_diagnostic_beside_the_doors_own_rule_never_an_override(toy_door, capsys, monkeypatch):
    """--dot-redraw on the gfs_v17 window: every random pair is read twice (direction and weight resized by 3) and
    woof.hex.dot_bar.judge_redraw, the plan route's judge, reads those readings BESIDE the door's own rule. A right
    transpose under a tangent with rounding of its own passes both. A transpose fault that keeps its reading fails.
    An error that changes its reading between the two sizes passes the redraw verdict and STILL FAILS the door (the
    tangent's linearity residual does not explain it): the word clears nothing. With no rounding at all the
    readings are zero and pass; the word costs one more tangent and one more adjoint a direction."""
    import sys
    from woof.hex import ad_doors as D
    from woof.hex import dot_bar as DB
    me = sys.modules[__name__]           # the toy's own sizes, widened so the squares pairs average the rounding
    monkeypatch.setattr(me, "NC", 600)
    monkeypatch.setattr(me, "NE", 900)
    bar = DB.bar_of(D.load_table())
    r = toy_door("adjoint-test")
    r.tangent = RoundedTangent(r, 3e-6)
    code = g._adjoint_test(r, _args(dot_directions=8, dot_redraw=True))
    out = capsys.readouterr().out
    check = r.receipts[-1]["check"]
    ws = check["whole_state_transpose"]
    rd = ws["redraw"]
    assert rd["judged"] and rd["n"] == 8 and rd["factor"] == DB.REDRAW_FACTOR
    assert rd["sigma"] > 4.0 and any(abs(a) > 4.0 for a in rd["first"])     # readings past the fixed bar of 4
    assert rd["first"] == [x["roundings"] for x in ws["directions"]]
    assert rd["second"] == [x["redraw"]["roundings"] for x in ws["directions"]]
    again = DB.judge_redraw(rd["first"], rd["second"], bar)                  # the plan route's judge, nothing else
    assert again["pass"] == rd["pass"] and again["sigma"] == rd["sigma"] and again["f"] == rd["f"]
    # the door's own rule is read as without the word: every pair over the bar is set beside the linearity residual
    assert all(x["exact"] or x["tangent_linearity"]["consistent"] for x in ws["directions"])
    assert all(x["squares_pass"] and x["pass"] for x in ws["directions"])
    assert rd["pass"] and ws["pass"] and check["parts"]["dot"] == "PASS" and code == 0
    assert "a diagnostic beside the verdict" in out and "--dot-redraw (diagnostic): PASS" in out
    # a transpose fault (the adjoint of w three parts in 1e5 too large) keeps its reading at both sizes
    r = toy_door("adjoint-test", ad_w=3e-5)
    r.tangent = RoundedTangent(r, 3e-6)
    assert g._adjoint_test(r, _args(dot_directions=8, dot_redraw=True)) == 3
    check = r.receipts[-1]["check"]
    rd = check["whole_state_transpose"]["redraw"]
    assert rd["judged"] and not rd["pass"] and not rd["no_kept_value"] and check["parts"]["dot"] == "FAIL"
    capsys.readouterr()
    # NEVER AN OVERRIDE: an adjoint error that changes between the two sizes reads as rounding to the redraw verdict
    # (PASS there), the tangent is exactly linear so its residual explains nothing, and the door FAILS as it does
    # without the word. The squares pairs are taken as passing so that the random pairs alone decide.
    whole = g.whole_state_transpose

    def squares_blind(*a, **k):
        x = whole(*a, **k)
        for q in x["squares"].values():
            q["pass"] = True
        return {**x, "squares_pass": True, "pass": x["exact"] or x["consistent_with_tangent_rounding"]}
    monkeypatch.setattr(g, "whole_state_transpose", squares_blind)
    r = toy_door("adjoint-test")
    r.adjoint = RoundedAdjoint(r, 3e-6)
    assert g._adjoint_test(r, _args(dot_directions=8)) == 3                       # without the word: FAIL
    r = toy_door("adjoint-test")
    r.adjoint = RoundedAdjoint(r, 3e-6)
    assert g._adjoint_test(r, _args(dot_directions=8, dot_redraw=True)) == 3      # with it: still FAIL
    out = capsys.readouterr().out
    check = r.receipts[-1]["check"]
    rd = check["whole_state_transpose"]["redraw"]
    assert rd["judged"] and rd["pass"] and rd["sigma"] > 4.0                     # the redraw verdict alone passes it
    assert check["parts"]["dot"] == "FAIL" and not check["whole_state_transpose"]["pass"]
    assert "beyond the tangent's own linearity residual" in out and "--dot-redraw (diagnostic): PASS" in out
    monkeypatch.setattr(g, "whole_state_transpose", whole)
    # no rounding at all: zero readings pass; and the cost is one more tangent and one more adjoint a direction
    r = toy_door("adjoint-test")
    tangents, adjoints = [], []
    run_tangent, run_adjoint = r.tangent, r.adjoint
    r.tangent = lambda d: (tangents.append(1), run_tangent(d))[1]
    r.adjoint = lambda w: (adjoints.append(1), run_adjoint(w))[1]
    assert g._adjoint_test(r, _args(dot_directions=8, dot_redraw=True)) == 0
    ws = r.receipts[-1]["check"]["whole_state_transpose"]
    rd = ws["redraw"]
    n_sp = len(ws["directions"][0]["start_species"])
    assert rd["pass"] and rd["each_limit"] == 4.0 and max(abs(m) for m in rd["means"]) < 0.5
    assert len(tangents) == 2 + (2 + n_sp) * 8 and len(adjoints) == 2 + (2 + 4 + n_sp) * 8
    # a rounded tangent: the resized tangent serves both the second reading and the linearity residual
    r = toy_door("adjoint-test")
    r.tangent = RoundedTangent(r, 3e-6)
    tangents = []
    rounded = r.tangent
    r.tangent = lambda d: (tangents.append(1), rounded(d))[1]
    assert g._adjoint_test(r, _args(dot_directions=8, dot_redraw=True)) == 0
    assert len(tangents) == 2 + (2 + n_sp) * 8
    # without the word nothing is read twice and the receipt says so
    r = toy_door("adjoint-test")
    assert g._adjoint_test(r, _args(dot_directions=2)) == 0
    ws = r.receipts[-1]["check"]["whole_state_transpose"]
    assert ws["redraw"] is None and all(x["redraw"] is None for x in ws["directions"])


def test_the_tangent_door_fails_a_tangent_off_by_a_steady_fraction(toy_door, capsys, tmp_path):
    r = toy_door("tangent", tl_only=0.03)                  # outside the bar: a wrong tangent
    code = g._tangent(r, _args())
    out = capsys.readouterr().out
    assert code == 3 and "gfs_v17 check FAIL" in out and "gfs_v17 check PASS" not in out
    assert "gfs_v17 check AGREES" not in out
    assert (tmp_path / "tangent.FAILED-CHECK.nc").is_file()
    (tmp_path / "tangent.FAILED-CHECK.nc").unlink()
    r = toy_door("tangent", tl_only=0.006)                 # inside the bar, with --proof: still a FAIL, withheld
    code = g._tangent(r, _args(proof=True))
    out = capsys.readouterr().out
    assert code == 3 and "gfs_v17 check FAIL" in out and "AGREES" not in out
    assert (tmp_path / "tangent.FAILED-CHECK.nc").is_file() and not (tmp_path / "tangent.nc").exists()
    (tmp_path / "tangent.FAILED-CHECK.nc").unlink()
    r = toy_door("tangent", tl_only=0.006)                 # inside the bar: offered with the fraction stated
    code = g._tangent(r, _args())
    out = capsys.readouterr().out
    assert code == 0 and "gfs_v17 check AGREES TO FIRST ORDER" in out and "gfs_v17 check PASS" not in out
    assert (tmp_path / "tangent.nc").is_file() and not (tmp_path / "tangent.FAILED-CHECK.nc").exists()
    r2 = toy_door("tangent")
    (tmp_path / "tangent.nc").unlink(missing_ok=True)
    assert g._tangent(r2, _args()) == 0          # offered: the toy's vapour tangent agrees to first order (linear)
    assert r2.receipts[-1]["check"]["offered"] is True
    (tmp_path / "tangent.nc").unlink(missing_ok=True)
    r2 = toy_door("tangent")
    assert g._tangent(r2, _args(proof=True)) == 0
    assert "gfs_v17 check PASS" in capsys.readouterr().out


def test_the_ladder_runs_from_the_largest_size_down_to_the_states_noise_floor():
    from woof.hex.ad import gfs_v17_verdict as V
    # binary32 state: the floor stops the ladder near h |slope| = floor, never under 4 decades
    sizes, how = V.ladder_sizes(1.0, 0.19, 6.4e-6)
    assert sizes[0] == 1.0 and len(sizes) == 2 * how["decades"] + 1 and how["decades"] == 4.5
    assert 0.19 * sizes[-1] <= 6.4e-6 * 1.0001 < 0.19 * sizes[-2]
    # a floor close to the slope still gives the house span (8 sizes or more over 4 decades)
    sizes, how = V.ladder_sizes(1.0, 0.19, 1e-2)
    assert how["decades"] == 4.0 and len(sizes) == 9 and abs(sizes[-1] - 1e-4) < 1e-12
    # binary64: capped at 6 decades
    sizes, how = V.ladder_sizes(0.1, 0.19, 1e-15)
    assert how["decades"] == 6.0 and len(sizes) == 13 and abs(sizes[-1] - 1e-7) < 1e-18
    # the floor is the house floor of the measure's terms in the state's precision
    x = {"a": np.full(100, 300.0), "b": np.ones(3)}
    seed = {"a": np.full(100, 0.01), "b": np.zeros(3)}
    assert V.noise_floor(seed, x, "f32") == pytest.approx(8 * 2.0 ** -23 * np.sqrt(100 * 9.0))
    assert V.noise_floor(seed, x, "f64") < V.noise_floor(seed, x, "f32") * 1e-8


def test_a_ladder_the_house_test_cannot_judge_is_not_judgeable():
    """--taylor with the old five sizes: under the house span, so not judgeable, and said why."""
    from woof.hex.ad import gfs_v17_verdict as V
    j = lambda h: 1.0 + 0.2 * h + 0.01 * h * h
    out = V.centred_ladder(j, 1.0, 0.2, V.sizes_given("1,0.3,0.1,0.03,0.01"), 1e-12, 1e-2)
    assert out["verdict"] == V.NOT_JUDGEABLE and "at least 8" in out["reason"]


def test_first_order_agreement_alone_is_never_a_pass():
    """The engine counts first-order agreement (centred ratio within 2 %, no second-order range) as passed for its
    binary32 kernels. The door never calls it PASS: inside its own bar it is AGREES TO FIRST ORDER (offered, exit
    0), outside the bar or under --proof it is NOT JUDGEABLE, and a first-order remainder with a steady fraction
    is a FAIL outside the bar or under --proof."""
    from woof.hex.ad import gfs_v17_verdict as V
    from woof.ad import gates as G
    sizes = [10.0 ** (-k / 2) for k in range(0, 9)]

    def res(ratio, slopes=None):
        return G.TaylorResult("first-order", sizes, [1e-3] * 9, [0.2] * 9, [ratio] * 9, slopes or [None] * 8, 0.2,
                              1e-3, window=(sizes[0], sizes[4]), reason="central difference within 2 %")
    steady = [1.0, 1.02, 0.98, 1.01] + [None] * 4
    assert V.verdict_of(res(1.004), 1e-2)[0] == V.AGREES != V.PASS
    assert V.verdict_of(res(1.004), 1e-2, proof=True)[0] == V.NOT_JUDGEABLE
    assert V.verdict_of(res(1.015), 1e-2)[0] == V.NOT_JUDGEABLE          # inside the house's 2 %, outside the bar
    assert V.verdict_of(res(1.004, steady), 1e-2)[0] == V.AGREES
    assert "steady" in V.verdict_of(res(1.004, steady), 1e-2)[1]
    assert V.verdict_of(res(1.004, steady), 1e-2, proof=True)[0] == V.FAIL
    assert V.verdict_of(res(1.015, steady), 1e-2)[0] == V.FAIL
    # the agreement is the longest run of sizes inside the bar, and needs three sizes over a decade
    mixed = res(1.004)
    mixed.ratios = [1.018, 1.012, 1.006, 1.003, 1.001] + [1.5] * 4
    doc = V.agreement(mixed, 1e-2)
    assert doc["sizes"] == 3 and doc["h_largest"] == sizes[2] and doc["h_smallest"] == sizes[4]
    mixed.ratios = [1.018, 1.012, 1.011, 1.003, 1.001] + [1.5] * 4
    assert V.agreement(mixed, 1e-2) is None and V.verdict_of(mixed, 1e-2)[0] == V.NOT_JUDGEABLE
    assert V.overall({"a": V.PASS, "b": V.NOT_JUDGEABLE}) == V.NOT_JUDGEABLE
    assert V.overall({"a": V.FAIL, "b": V.NOT_JUDGEABLE}) == V.FAIL
    assert V.overall({"a": V.PASS, "b": V.AGREES}) == V.AGREES
    assert V.overall({"a": V.AGREES, "b": V.NOT_JUDGEABLE}) == V.NOT_JUDGEABLE
    assert V.overall({"a": V.AGREES, "b": V.FAIL}) == V.FAIL
    assert V.EXIT == {"PASS": 0, "AGREES TO FIRST ORDER": 0, "STABILISED AGREES": 0,
                      "RIGHT DERIVATIVE, THE FORWARD BENDS": 0, "HOLDS AT THE SIZE OF AN EDIT": 0, "FAIL": 3, "NOT JUDGEABLE": 4}
    assert V.OFFERED == ("PASS", "AGREES TO FIRST ORDER", "STABILISED AGREES", "RIGHT DERIVATIVE, THE FORWARD BENDS",
                         "HOLDS AT THE SIZE OF AN EDIT")


def test_the_agreement_is_looked_for_over_the_whole_ladder_above_the_noise_floor():
    """The 120 km two-step sensitivity ladder of 2 Dec 2026 (its own printed rows): the house test names h 0.1 to
    0.001 (its longest range inside 2 %), where 1.0158 at h 0.01 leaves no three sizes inside the bar, and the four
    sizes h 0.00316 to 0.0001 read 0.9955 to 0.9996. The door looked only inside the house's range and said NOT
    JUDGEABLE. The run is the ladder's: four sizes over a decade and a half, offered with the sizes outside the bar
    said beside it; --proof still offers nothing, a size under the noise floor never counts, and the same ladder
    with the gradient 3 per cent off is not offered."""
    from woof.hex.ad import gfs_v17_verdict as V
    from woof.ad import gates as G
    sizes = [10.0 ** (-k / 2) for k in range(10)]
    up = [2.327360e-01, 7.348354e-02, 2.382018e-02, 7.591880e-03, 2.426783e-03, 7.526578e-04, 2.390900e-04,
          7.927339e-05, 2.744144e-05, -2.285504e-07]
    down = [-2.287003e-01, -7.420668e-02, -2.396962e-02, -7.623353e-03, -2.424444e-03, -7.546778e-04, -2.384371e-04,
            -7.810080e-05, -2.632707e-05, -2.546896e-07]
    ratios = [0.966218, 0.977944, 1.000688, 1.007506, 1.015788, 0.998270, 0.999564, 0.998059, 0.995475, 0.161949]
    cen = [(a - b) / (2 * h) for a, b, h in zip(up, down, sizes)]
    grad, floor = 2.387850e-01, 8.527e-06

    def res(rs):
        return G.TaylorResult("first-order", sizes, [1e-4] * 10, cen, list(rs), [0.95, 3.08, 0.31, 0.05] + [None] * 5,
                              grad, floor, window=(sizes[2], sizes[6]), reason="central difference within 2 %")
    verdict, why = V.verdict_of(res(ratios), 1e-2)
    assert verdict == V.AGREES, why
    doc = V.agreement(res(ratios), 1e-2)
    assert (doc["sizes"], doc["h_largest"], doc["h_smallest"]) == (4, sizes[5], sizes[8])
    assert doc["ratio_min"] == 0.995475 and doc["ratio_max"] == 0.999564
    # what is outside the bar is said, never hidden: h 1, 0.316 and 0.01 (the last size is under the floor)
    assert doc["outside"] == {"sizes": 3, "h_largest": sizes[0], "h_smallest": sizes[4], "ratio_min": 0.966218,
                              "ratio_max": 1.015788}
    assert "1.015788" in why and "0.966218" in why and "outside the bar at 3 other sizes" in why
    assert V.verdict_of(res(ratios), 1e-2, proof=True)[0] == V.NOT_JUDGEABLE
    # a size whose first-order change is under the noise floor does not count, whatever it reads
    under = ratios[:9] + [1.0]
    assert sizes[9] * grad < floor and V.agreement(res(under), 1e-2)["h_smallest"] == sizes[8]
    # two sizes inside the bar are not a run, and one size outside it ends a run
    broken = list(ratios)
    broken[7] = 1.011
    assert V.agreement(res(broken), 1e-2) is None and V.verdict_of(res(broken), 1e-2)[0] == V.NOT_JUDGEABLE
    # the gradient 3 per cent too large: nothing is inside the bar, by the house test from the same forwards too
    off = [r / 1.03 for r in ratios]
    assert V.agreement(res(off), 1e-2) is None and V.verdict_of(res(off), 1e-2)[0] not in V.OFFERED
    j0 = 307.088839
    house = G.taylor_test(j0, [j0 + a for a in up], [j0 + b for b in down], sizes, 1.03 * grad, floor=floor,
                          central_derivatives=[1.03 * c / r for c, r in zip(cen, ratios)],
                          plus_derivatives=[1.03 * c / r for c, r in zip(cen, ratios)])
    assert V.verdict_of(house, 1e-2)[0] not in V.OFFERED


def test_a_ladder_inside_the_bar_only_near_the_noise_floor_is_not_judgeable_and_a_wrong_gradient_still_fails():
    """The 120 km sensitivity over ONE step of 2 Dec 2026 (its own receipt's rows): 0.952 to 1.062 at h 1 to 0.001 K,
    1.0001 and 1.0044 at h 3.2e-4 and 1e-4, 0.982 at 3.2e-5 (1.7 times the floor). The house's last case read it
    FAIL ('smooth somewhere'), which says the gradient is wrong; two sizes near the floor are under the house's
    minimum for agreement, so the door says NOT JUDGEABLE, offers nothing, names the binary64 check, and the same
    forwards judged against a gradient 3 per cent off either way still FAIL. Inside the bar at the larger sizes with
    the smaller ones a steady 3 per cent off is a wrong gradient and FAILs."""
    from woof.hex.ad import gfs_v17_verdict as V
    from woof.ad import gates as G
    sizes = [10.0 ** (-k / 2) for k in range(11)]
    up = [4.382871593799109e-01, 1.4184892375175195e-01, 4.570959114010975e-02, 1.606590921795714e-02,
          4.636596363411627e-03, 1.5253993790906861e-03, 5.118121248415264e-04, 1.4182001984863746e-04,
          5.1949124099337496e-05, 1.9831911913570366e-05, 0.0]
    down = [-4.2743473201744564e-01, -1.3995674499886945e-01, -4.3161910091555455e-02, -1.4417680031669988e-02,
            -4.609344890980083e-03, -1.4385471995410626e-03, -4.5372874279792086e-04, -1.4066628466480324e-04,
            -5.137764480878104e-05, -1.8862922104290192e-05, 0.0]
    along = [0.4547224750898108, 0.4547228530601286, 0.454723931051809, 0.4547241022670342, 0.4547165793803709,
             0.4547007766729139, 0.4547138829674612, 0.4465919840745223, 0.5143492588999162, 0.6229096050792802, 0.0]
    ratios = [0.9519233585566346, 0.979880123466175, 0.9772028165099983, 1.0599567166690003, 1.0166707872177088,
              1.030658240801946, 1.0617015488270678, 1.0001300537419762, 1.0044417010448556, 0.9821955559910667]
    grad, floor, j0 = 0.4547224060070278, 8.528882594299629e-06, 307.163051
    cen = [(a - b) / (2 * h) for a, b, h in zip(up, down, sizes)]
    central = [c / r for c, r in zip(cen, ratios)] + [0.0]

    def house(scale):
        return G.taylor_test(j0, [j0 + a for a in up], [j0 + b for b in down], sizes, scale * grad, floor=floor,
                             plus_derivatives=[scale * a for a in along],
                             central_derivatives=[scale * c for c in central])
    res = house(1.0)
    assert res.outcome == "fail" and res.window is None, res.reason
    assert [round(r, 4) for r in res.ratios[7:9]] == [1.0001, 1.0044]
    for proof in (False, True):
        verdict, why = V.verdict_of(res, 1e-2, proof=proof)
        assert verdict == V.NOT_JUDGEABLE, why
        assert "1.000130 to 1.004442" in why and "--check-precision f64" in why
        assert "0.951923 to 1.061702" in why
    near = V.agrees_only_near_floor(res, 1e-2)
    assert (near["sizes"], near["h_largest"], near["h_smallest"]) == (2, sizes[7], sizes[8])
    assert near["outside"]["sizes"] == 7 and near["below"]["sizes"] == 1
    # the same forwards against a gradient 3 per cent too large or too small: a wrong gradient, FAIL
    for scale in (1.03, 1.0 / 1.03, 0.97):
        wrong = house(scale)
        assert V.agrees_only_near_floor(wrong, 1e-2) is None
        assert V.verdict_of(wrong, 1e-2)[0] == V.FAIL
    # inside the bar at larger sizes, a steady 4 per cent off below them: a wrong gradient, FAIL
    flip = list(ratios[:4]) + [1.004, 0.998, 0.96, 0.96, 0.961, 0.959]
    res2 = G.TaylorResult("fail", sizes[:10], [1e-4] * 10, cen[:10], flip, [None] * 9, grad, floor,
                          reason="no Taylor range, no first-order agreement, and the forward is smooth somewhere")
    assert V.agrees_only_near_floor(res2, 1e-2) is None and V.verdict_of(res2, 1e-2)[0] == V.FAIL
    # one size inside the bar near the floor is not enough for that case; the three finest sizes (1.0001, 1.0151,
    # 0.9822) still sit inside the house's 2 % band with nothing finer against them, so the ladder cannot settle it
    # (agrees_in_band_unsettled); with the finest reading 4 per cent off, nothing is inside the band to settle: FAIL
    one = list(ratios)
    one[8] = 1.0151
    res3 = G.TaylorResult("fail", sizes[:10], [1e-4] * 10, cen[:10], one, [None] * 9, grad, floor,
                          reason="no Taylor range, no first-order agreement, and the forward is smooth somewhere")
    assert V.agrees_only_near_floor(res3, 1e-2) is None
    assert V.verdict_of(res3, 1e-2)[0] == V.NOT_JUDGEABLE and V.agrees_in_band_unsettled(res3, 1e-2)["sizes"] == 3
    one[9] = 0.96
    res4 = G.TaylorResult("fail", sizes[:10], [1e-4] * 10, cen[:10], one, [None] * 9, grad, floor,
                          reason="no Taylor range, no first-order agreement, and the forward is smooth somewhere")
    assert V.agrees_in_band_unsettled(res4, 1e-2) is None and V.verdict_of(res4, 1e-2)[0] == V.FAIL
    # the receipt names the case
    doc = V.centred_ladder(lambda h: j0 + (up[sizes.index(abs(h))] if h > 0 else down[sizes.index(abs(h))]), j0,
                           grad, sizes, floor, 1e-2,
                           realised=lambda h: (along[sizes.index(abs(h))] * h if h > 0
                                               else h * (2 * central[sizes.index(abs(h))]
                                                         - along[sizes.index(abs(h))])))
    assert doc["verdict"] == V.NOT_JUDGEABLE and doc["near_floor"]["sizes"] == 2


def test_proof_is_a_word_of_the_gfs_v17_window_only():
    """--proof on another suite would be read by nothing: refused by name before anything runs."""
    from woof.hex import ad_doors as D
    args = argparse.Namespace(suite="hrrrv5", ad_backend="plan", reverse=None, proof=True)
    with pytest.raises(D.AdDoorError, match="--proof"):
        D.gfs_v17_window(args, "sensitivity")
    args.proof = False
    assert D.gfs_v17_window(args, "sensitivity") is None


def _rows(grad, ratios, sizes=(0.3, 0.1, 0.03)):
    return [{"h": h, "centred": r * grad, "ratio": r} for h, r in zip(sizes, ratios)]


def test_a_multiplier_is_judged_at_three_sizes_and_noise_is_not_called_a_wrong_gradient():
    """param-grad's multipliers alone. The 120 km two-step readings of 2 Dec 2026: vapour 0.950, 0.946, 0.906 (the
    gradient right outside 30 of 596 columns that change branch in the second step's physics) and TKE 0.032, 0.131
    (a forward far from linear in that multiplier) were printed FAIL by the one-size rule."""
    from woof.hex.ad import gfs_v17_verdict as V
    bar = 1e-2
    assert V.multiplier_verdict(_rows(5e-3, [1.002253, 1.000104, 0.999664]), bar)["verdict"] == V.AGREES
    assert V.multiplier_verdict(_rows(-4e-2, [0.9790, 0.9951, 1.0004]), bar)["verdict"] == V.AGREES      # two sizes
    vapour = V.multiplier_verdict(_rows(6.284212e-03, [0.950055, 0.945596, 0.906056]), bar)
    assert vapour["verdict"] == V.NOT_JUDGEABLE and "not steady" in vapour["reason"] and "0.906056" in vapour["reason"]
    assert V.multiplier_verdict(_rows(7.425551e-03, [0.011, 0.032, 0.131]), bar)["verdict"] == V.NOT_JUDGEABLE
    assert V.multiplier_verdict(_rows(1e-3, [1.2, 1.004, 0.9]), bar)["verdict"] == V.NOT_JUDGEABLE       # one size inside
    assert V.multiplier_verdict(_rows(1e-3, [1.004, -1.003, 1.002]), bar)["verdict"] == V.NOT_JUDGEABLE  # sign changes
    # a gradient off by a steady fraction is still a FAIL: the gap it leaves shrinks with the size
    off = V.multiplier_verdict(_rows(1e-3, [0.951, 0.950, 0.949]), bar)
    assert off["verdict"] == V.FAIL and "steady fraction" in off["reason"]
    assert V.multiplier_verdict(_rows(1e-3, [float("nan"), 1.0, 1.0]), bar)["verdict"] == V.FAIL
    # --proof: the smallest size alone, PASS or FAIL, as before
    assert V.multiplier_verdict(_rows(1e-3, [0.906056], (0.03,)), bar, proof=True)["verdict"] == V.FAIL
    assert V.multiplier_verdict(_rows(1e-3, [1.004], (0.03,)), bar, proof=True)["verdict"] == V.PASS


def test_a_multipliers_coarse_agreement_does_not_clear_a_finer_size_resolved_outside_the_bar():
    """Two coarse sizes inside the bar offered a multiplier whose finest size, the one nearest the derivative, read 3
    per cent off. It is read by the ladder's own rule: one finer size resolved outside the bar is NOT JUDGEABLE, two
    that settle there are a FAIL, a size whose rounding share is over the bar does not speak."""
    from woof.hex.ad import gfs_v17_verdict as V
    bar = 1e-2
    for ratios in ([1.0, 1.0, 1.03], [1.0, 1.0, 0.97], [1.0004, 0.9951, 0.9790]):
        for grad in (1.0, -4e-2):
            doc = V.multiplier_verdict(_rows(grad, ratios), bar, floor=1e-9)
            assert doc["verdict"] == V.NOT_JUDGEABLE, (ratios, doc["reason"])
            assert "contradicted" in doc["reason"] and "agreement" not in doc
            assert V.multiplier_verdict(_rows(grad, ratios), bar)["verdict"] == V.NOT_JUDGEABLE    # no floor given
    four = V.multiplier_verdict(_rows(1.0, [1.0, 1.0, 1.03, 1.0301], (0.3, 0.1, 0.03, 0.01)), bar)
    assert four["verdict"] == V.FAIL and "converges outside the bar" in four["reason"]
    # floor / (h |J'd|) at h 0.03 is 0.0333, over the bar: that size reads the state's rounding, not the derivative
    assert V.multiplier_verdict(_rows(1.0, [1.0, 1.0, 1.03]), bar, floor=1e-3)["verdict"] == V.AGREES
    # the same rule on both readings of --branch-judge (whole mesh, and the smooth columns)
    summary = {"total_columns": 100, "smooth_count": 100, "changed_count": 0, "changed_fraction": 0.0,
               "changed_cells": [], "by_scheme": {}, "by_size": []}
    rows = [{**row, "dJ_plus": row["h"], "dJ_minus": -row["h"]} for row in _rows(1.0, [1.0, 1.0, 1.03])]
    kw = dict(measure_weight_share=0.0, deriv_full=1.0, deriv_smooth=1.0, bar=bar)
    doc = V.branch_judged_multiplier(rows, rows, summary, floor_smooth=1e-9, floor_full=1e-9, **kw)
    assert doc["verdict"] == V.NOT_JUDGEABLE and doc["smooth_columns"]["verdict"] == V.NOT_JUDGEABLE


def test_a_multiplier_the_model_does_not_follow_at_the_size_of_a_change_is_no_term_to_act_on(monkeypatch, capsys):
    """The readings of the 120 km, 2-step window of 20 Dec 2026. THE BREAKAGE THIS PREVENTS: turbulence energy's multiplier, exact at
    1 +/- 1e-6 and the second largest, gave -5 % to 11 % of its prediction at 0.1 and 0.3 and was offered like the others."""
    from woof.hex.ad import gfs_v17_verdict as V
    read = {"theta": (-4.2224534e-2, {0.3: (-1.29074e-2, 1.24219e-2), 0.1: (-4.27435e-3, 4.21651e-3), 0.03: (-1.2669e-3, 1.26441e-3)}),
            "sgs_tke": (7.4511202e-3, {0.3: (-7.94836e-5, -7.68206e-5), 0.1: (-4.03236e-5, -8.36827e-5), 0.03: (1.57258e-6, -5.63872e-5)}),
            "qv": (6.1661410e-3, {0.3: (1.57492e-3, -1.7838e-3), 0.1: (5.47698e-4, -5.70089e-4), 0.03: (1.57888e-4, -1.9651e-4)}),
            "qc": (-1.1058636e-3, {0.3: (-3.25523e-4, 3.30045e-4), 0.1: (-1.09665e-4, 1.10762e-4), 0.03: (-3.65459e-5, 3.32686e-5)})}
    true = {**dict.fromkeys(g.PARAMS, 0.0), **{f: grad for f, (grad, _) in read.items()}}

    def fs(run, alpha, only=None):
        names = list(true) if only is None else ([only] if isinstance(only, str) else list(only))
        d = round(alpha - 1.0, 9)
        one = lambda f: read[f][1][abs(d)][0 if d > 0 else 1] if f in read and abs(d) in read[f][1] else true[f] * d
        return {"j": 100.0 + sum(one(f) for f in names)}
    r, _ = _pg_case(true, true)
    assert _pg_door(monkeypatch, r, fs) == 0
    out, check, params = capsys.readouterr().out, r.doc["check"], r.doc["params"]
    assert check["verdict"] == V.RIGHT and check["alone"]["sgs_tke"]["verdict"] == V.RIGHT
    assert set(params["gradient"]) == {"theta", "qv", "qc"} and check["not_followed"] == ["sgs_tke"]
    assert params["not_offered"]["sgs_tke"]["value"] == pytest.approx(7.4511202e-3)
    assert "1 + 0.1 gets -5 % and 1 - 0.1 11 %" in params["not_offered"]["sgs_tke"]["why"]
    assert check["not_offered"] == [] and set(check["moved_together"]) == {"theta", "sgs_tke", "qv", "qc"}
    last = out.strip().splitlines()[-1]
    assert "so offered: alpha_theta" in last and "Not to act on: alpha_sgs_tke" in last and "Not checked: alpha_u" in last
    near = {"reach": [{"h": 0.3, "up": 0.85, "down": 0.96}, {"h": 0.1, "up": 0.89, "down": 0.92}]}
    assert V.follows_a_change(near) and V.follows_a_change({}) and not V.follows_a_change({"reach": [{"h": 0.1, "up": 0.6, "down": 0.9}]})


def _pg_door(monkeypatch, r, fs, **words):
    monkeypatch.setattr(g, "region_weights", lambda *a: (None, "toy", [0]))
    monkeypatch.setattr(g, "_jfun", lambda *a, **k: (lambda x: x["j"]))
    monkeypatch.setattr(g, "metric_seed", lambda *a, **k: {"j": 1.0})
    monkeypatch.setattr(g, "tendency_dot", lambda a, b: a * b)
    monkeypatch.setattr(g, "_forward_scaled", fs)
    return g._param_grad(r, _args(**words))


def test_param_grad_does_not_offer_a_multiplier_its_finest_size_contradicts(monkeypatch, capsys):
    """Through the door: qv's forward follows its gradient at 1 +/- 0.3 and 0.1 and is 3 per cent off at 0.03 and below. The door
    offered it as agreeing. The small sizes in binary64 find the derivative wrong: it is named, a FAIL and not offered, however
    well the forward follows it at the size of a change."""
    true = dict.fromkeys(g.PARAMS, 0.0)
    true.update(zip(g.PARAMS[:4], [10.0, 9.0, 8.0, 7.0]))

    def fs(run, alpha, only=None):
        names = list(true) if only is None else ([only] if isinstance(only, str) else list(only))
        d = alpha - 1.0
        return {"j": 100.0 + sum(true[f] * d * (1.03 if f == "qv" and abs(d) < 0.05 else 1.0) for f in names)}
    r, _ = _pg_case(true, true)
    assert _pg_door(monkeypatch, r, fs, proof=False) == 3
    check = r.doc["check"]
    assert check["verdict"] == "FAIL" and check["failing"] == ["qv"] and check["alone"]["qv"]["at_its_own_sizes"] == "NOT JUDGEABLE"
    assert "alpha_qv in binary64" in check["alone"]["qv"]["reason"] and "the gradient is off" in check["alone"]["qv"]["reason"]
    assert "qv" not in r.doc["params"]["gradient"] and "qv" not in check["moved_together"]
    assert set(r.doc["params"]["gradient"]) == set(g.PARAMS[:4]) - {"qv"}
    r, _ = _pg_case(true, true)
    assert _pg_door(monkeypatch, r, fs, proof=True) == 3 and "qv" not in r.doc["params"]["gradient"]
    assert r.doc["check"]["alone"]["qv"]["verdict"] == "FAIL" and "small_sizes" not in r.doc["check"]["alone"]["qv"]


def test_a_damped_window_s_multipliers_are_read_at_the_size_of_a_change(monkeypatch, capsys):
    """A damped gradient is not the exact derivative: the small sizes would call every one of its multipliers wrong. Theta's here is
    0.9 of the forward's own at every size, qv's twice it."""
    from woof.hex.ad import gfs_v17_verdict as V
    true = {**dict.fromkeys(g.PARAMS, 0.0), "theta": 10.0, "qv": 9.0}
    off, runs = {"theta": 0.9, "qv": 2.0}, []

    def fs(run, alpha, only=None):
        names = list(true) if only is None else ([only] if isinstance(only, str) else list(only))
        runs.append((run.check_precision, round(abs(alpha - 1.0), 9), tuple(names)))
        return {"j": 100.0 + sum(true[f] * off.get(f, 1.0) * (alpha - 1.0) for f in names)}
    r, _ = _pg_case(true, true)
    assert _pg_door(monkeypatch, r, fs) == 3 and r.doc["check"]["alone"]["theta"]["verdict"] == V.FAIL     # the exact reverse: wrong
    monkeypatch.setattr(g, "stabilised", lambda r: True)
    runs.clear()
    r, _ = _pg_case(true, true)
    assert _pg_door(monkeypatch, r, fs) == 0
    check = r.doc["check"]
    assert check["verdict"] == check["alone"]["theta"]["verdict"] == V.HOLDS
    assert check["alone"]["qv"]["verdict"] == V.NOT_JUDGEABLE and set(r.doc["params"]["gradient"]) == {"theta"}
    assert "particle size" in check["alone"]["theta"]["reason"]
    assert {(p, h) for p, h, _ in runs} == {("f32", 0.3), ("f32", 0.1)} and len(runs) == 10               # four each, two together


def test_a_multiplier_the_model_follows_at_the_size_of_a_change_is_offered_as_that(monkeypatch, capsys):
    """The readings of the 240 km, 2-step window of 19 Dec 2026. THE BREAKAGE THIS PREVENTS: theta's, the largest by eleven times,
    was withheld and u's offered, so a question about the physics would have changed u."""
    from woof.hex.ad import gfs_v17_verdict as V
    read = {"theta": (2.862719, [(0.3, 8.605266e-1, -8.542953e-1), (0.1, 2.837168e-1, -3.103786e-1), (0.03, 8.565269e-2, -8.964934e-2)]),
            "qv": (3.100405e-1, [(0.3, 8.802873e-2, -9.950085e-2), (0.1, 2.676334e-2, -3.414412e-2), (0.03, 1.019833e-2, -1.358200e-2)]),
            "u": (2.526053e-1, [(0.3, 8.308900e-2, -7.918564e-2), (0.1, 2.539989e-2, -2.508347e-2), (0.03, 7.465516e-3, -7.789586e-3)]),
            "v": (2.035470e-1, [(0.3, 5.462944e-2, -6.588692e-2), (0.1, 1.950191e-2, -2.090934e-2), (0.03, 6.156194e-3, -6.363507e-3)])}

    def rows(grad, seen):
        return [{"h": h, "dJ_plus": up, "dJ_minus": down, "centred": (up - down) / (2 * h), "ratio": (up - down) / (2 * h * grad)}
                for h, up, down in seen]
    got = {}
    for f, (grad, seen) in read.items():
        doc = V.multiplier_verdict(rows(grad, seen), 0.01, floor=3.206e-3)
        got[f] = V.multiplier_holds(doc, grad)
        assert (got[f] is doc) == (f == "u")                              # one its own sizes judged keeps that verdict
    assert {f: d["verdict"] for f, d in got.items()} == {"theta": V.HOLDS, "qv": V.HOLDS, "u": V.AGREES, "v": V.HOLDS}
    assert "1 + 0.1 gets 99 % and 1 - 0.1 108 %" in got["theta"]["reason"] and "could not be judged" in got["theta"]["reason"]
    assert V.multipliers_overall(got) == (V.HOLDS, ["theta", "qv", "u", "v"], [])
    # up and down each on its own: 1.35 and 0.75 average to 1.05, and the change up is outside the range
    uneven = rows(1.0, [(0.3, 0.405, -0.225), (0.1, 0.1, -0.1), (0.03, 0.05, -0.05)])
    doc = V.multiplier_verdict(uneven, 0.01)
    assert doc["verdict"] == V.NOT_JUDGEABLE and V.multiplier_holds(doc, 1.0)["verdict"] == V.NOT_JUDGEABLE
    # the other way: the sign is wrong.  One size is not enough for a multiplier.  A gradient found wrong stays refused.
    back = V.multiplier_verdict(rows(1.0, [(0.3, -0.3, 0.3), (0.1, -0.1, 0.1), (0.03, 0.01, -0.01)]), 0.01)
    assert V.multiplier_holds(back, 1.0)["verdict"] == back["verdict"] != V.HOLDS
    small = V.multiplier_verdict(rows(1.0, [(0.1, 0.1, -0.1), (0.03, 0.04, -0.04)]), 0.01)
    assert small["verdict"] == V.NOT_JUDGEABLE == V.multiplier_holds(small, 1.0)["verdict"]
    assert V.multiplier_holds(small, 1.0, at_least=1)["verdict"] == V.HOLDS                   # the offered ones together
    steady = V.multiplier_verdict(rows(1.0, [(h, 1.05 * h, -1.05 * h) for h in (0.3, 0.1, 0.03)]), 0.01)
    assert steady["verdict"] == V.FAIL == V.multiplier_holds(steady, 1.0)["verdict"]

    # through the door: the small sizes in binary64 find every derivative right, so each is offered, with what a change gets beside it
    true = {**dict.fromkeys(g.PARAMS, 0.0), **{f: grad for f, (grad, _) in read.items()}}
    at = {f: {h: (up, down) for h, up, down in seen} for f, (_, seen) in read.items()}
    runs, stops = [], []

    def fs(run, alpha, only=None):
        names = list(true) if only is None else ([only] if isinstance(only, str) else list(only))
        d = round(alpha - 1.0, 9)
        runs.append((run.check_precision, abs(d), tuple(names)))
        if run.check_precision == "f64" and abs(d) in stops:
            raise FloatingPointError("recovery refused non-finite candidate")
        one = lambda f: at[f][abs(d)][0 if d > 0 else 1] if f in at and abs(d) in at[f] else true[f] * d
        return {"j": 100.0 + sum(one(f) for f in names)}
    r, _ = _pg_case(true, true)
    assert _pg_door(monkeypatch, r, fs) == 0
    out, check = capsys.readouterr().out, r.doc["check"]
    assert check["verdict"] == V.RIGHT and check["offered"] is True and check["not_offered"] == []
    assert {f: d["verdict"] for f, d in check["alone"].items()} == {"theta": V.RIGHT, "qv": V.RIGHT, "u": V.AGREES, "v": V.RIGHT}
    assert max(r.doc["params"]["gradient"].items(), key=lambda kv: abs(kv[1]))[0] == "theta"
    assert set(check["moved_together"]) == {"theta", "qv", "u", "v"} and check["parts"]["together"] == V.AGREES
    assert "alpha_theta alone: RIGHT DERIVATIVE, THE FORWARD BENDS" in out and "1 + 0.1 gets 99 % and 1 - 0.1 108 %" in out
    # 24 runs alone in binary32, 12 in binary64 for the three those could not judge and 4 together: no run of the old ladder
    assert len(runs) == 40 and not [x for x in runs if x[0] == "f32" and len(x[2]) > 1]
    assert r.check_precision == "f32"                                       # the run's own word is back

    # the first small size stops the model: the next two decide
    stops[:] = [1e-6]
    r, _ = _pg_case(true, true)
    assert _pg_door(monkeypatch, r, fs) == 0 and r.doc["check"]["verdict"] == V.RIGHT and "not read" in capsys.readouterr().out
    # every small size stops it: offered by what the forward gives at the size of a change, said so, and the offered ones so too
    stops[:] = list(g.MULTIPLIER_RIGHT_SIZES)
    r, _ = _pg_case(true, true)
    assert _pg_door(monkeypatch, r, fs) == 0
    out, check = capsys.readouterr().out, r.doc["check"]
    assert check["verdict"] == V.HOLDS == check["parts"]["together"] and check["alone"]["theta"]["verdict"] == V.HOLDS
    assert "alpha_theta alone: HOLDS AT THE SIZE OF AN EDIT" in out and "could not be judged" in out and "stopped at h=1e-06" in out


def test_the_real_small_sizes_of_the_240_km_multipliers_are_right():
    """dJ up and down at 1 +/- 1e-6 in binary64 with the switches held, the 240 km, 2-step window, 19 Dec 2026, and the same at half
    the change: each inside 1e-4 of its gradient, where 1 +/- 0.03 in binary32 read 1.021, 1.278 and 1.025."""
    from woof.hex.ad import gfs_v17_verdict as V
    for grad, up, down in ((2.862719, 2.862624e-6, -2.862595e-6), (3.100405e-1, 3.100577e-7, -3.100286e-7),
                           (2.526053e-1, 2.526067e-7, -2.526067e-7)):
        ratio, uneven = (up - down) / (2e-6 * grad), abs(up + down) / (2e-6 * grad)
        rows = [{"h": h, "ratio": ratio, "asymmetry": uneven, "q": 5.971e-12 / (h * grad), "resolved": True} for h in (1e-6, 1e-7)]
        assert abs(ratio - 1.0) < 1e-4 and V.one_direction_verdict(rows, 0.01, "alpha")["verdict"] == V.AGREES


def test_the_multipliers_together_offer_only_what_was_judged():
    from woof.hex.ad import gfs_v17_verdict as V
    a, n, f, p = ({"verdict": V.AGREES}, {"verdict": V.NOT_JUDGEABLE}, {"verdict": V.FAIL}, {"verdict": V.PASS})
    assert V.multipliers_overall({"theta": a, "qv": n, "sgs_tke": n}) == (V.AGREES, ["theta"], ["qv", "sgs_tke"])
    assert V.multipliers_overall({"qv": n, "sgs_tke": n}) == (V.NOT_JUDGEABLE, [], ["qv", "sgs_tke"])
    assert V.multipliers_overall({"theta": a, "qv": f, "sgs_tke": n})[0] == V.FAIL
    assert V.multipliers_overall({"theta": p, "qv": p}) == (V.PASS, ["theta", "qv"], [])
    assert V.multipliers_overall({}) == (V.NOT_JUDGEABLE, [], [])       # zero comparisons are not a check
    tend = {"dtheta": 2.0, "dqv": 3.0, "dsgs_tke": 5.0}
    assert g.scale_tendencies(tend, 2.0, only=["theta", "qv"]) == {"dtheta": 4.0, "dqv": 6.0, "dsgs_tke": 5.0}
    assert g.scale_tendencies(tend, 2.0, only="qv") == {"dtheta": 2.0, "dqv": 6.0, "dsgs_tke": 5.0}
    assert g.scale_tendencies(tend, 2.0) == {"dtheta": 4.0, "dqv": 6.0, "dsgs_tke": 10.0}


def test_param_grad_names_what_it_cannot_judge_and_moves_only_the_rest_together(monkeypatch, capsys, tmp_path):
    """The door's own code on a made-up window: the heating multiplier agrees, the vapour multiplier's difference
    is not steady (one absolute gap at every size), so vapour is named, kept out of the offered gradient, and the
    together ladder moves every multiplier but it."""
    from woof.hex.ad import gfs_v17_verdict as V
    true = {"theta": -4.0e-2, "qv": 6.0e-3}
    calls = []

    class Op:
        def ad_step(self, k, atend, a_pool, dt):
            return None

    class Win:
        physics_op = Op()
        ext_tables = [{"theta": 1.0, "qv": 1.0}]

    class R:
        window, out, steps, dt, column, precision, door = Win(), tmp_path, 2, 720.0, None, "f64", "param-grad"
        receipts = []
        check_precision = "f32"

        def check_base(self, jf, j0, xN, **kw):
            self.f64_parity = {"within": True} if getattr(self, "check_precision", "f32") == "f64" else None
            return j0, xN

        def forward(self):
            return {"J": 300.0}

        def adjoint(self, seed):
            return self.window.physics_op.ad_step(0, {"dtheta": true["theta"], "dqv": true["qv"]}, None, self.dt)

        def receipt(self, extra):
            self.receipts.append(json.loads(json.dumps(extra, default=str)))

    def forward_scaled(r, alpha, only=None):
        names = list(g.PARAMS) if only is None else ([only] if isinstance(only, str) else list(only))
        calls.append((round(alpha - 1.0, 6), tuple(names)))
        j = 300.0 + sum(true.get(f, 0.0) * (alpha - 1.0) for f in names)
        if "qv" in names:          # a jump of one absolute size, whatever the step: not a derivative, at no size of a change
            j += 3.0e-4 * (1.0 if alpha > 1.0 else -1.0)
        return {"J": j}

    def ladder(run, args, j_at, j0, slope, seed, xN, bar, top, realised=None):
        ratio = (j_at(top) - j_at(-top)) / (2.0 * top * slope)
        return {"verdict": V.AGREES if abs(ratio - 1.0) <= bar else V.FAIL, "reason": f"toy ladder {ratio:.6f}",
                "rows": []}

    monkeypatch.setattr(g, "region_weights", lambda run, args, door: (None, "toy region", [0]))
    monkeypatch.setattr(g, "_jfun", lambda name, w, levels, column=None: (lambda x: x["J"]))
    monkeypatch.setattr(g, "metric_seed", lambda *a, **k: {})
    monkeypatch.setattr(g, "tendency_dot", lambda a, b: a * b)
    monkeypatch.setattr(g, "_forward_scaled", forward_scaled)
    monkeypatch.setattr(g, "ladder", ladder)
    r = R()
    code = g._param_grad(r, _args())
    out = capsys.readouterr().out
    doc = r.receipts[-1]
    check = doc["check"]
    assert check["alone"]["theta"]["verdict"] == V.AGREES and check["alone"]["qv"]["verdict"] == V.NOT_JUDGEABLE
    assert [row["h"] for row in check["alone"]["qv"]["rows"]] == [0.3, 0.1, 0.03]
    assert check["not_offered"] == ["qv"] and "qv" not in doc["params"]["gradient"]
    assert doc["params"]["not_offered"]["qv"]["value"] == true["qv"] and doc["params"]["gradient"]["theta"] == true["theta"]
    assert "dJ/d(alpha_qv) is NOT OFFERED" in out and "not offered: alpha_qv" in out
    # the offered multipliers only are moved together: theta (every other one is not checked alone)
    assert check["moved_together"] == ["theta"] and check["not_checked_alone"] == [
        f for f in g.PARAMS if f not in ("theta", "qv")]
    assert check["verdict"] == V.AGREES and code == 0 and check["offered"] is True and check["failing"] == []
    # --proof: one size, the rule before: vapour at 0.03 is outside the bar and the door FAILS
    r = R()
    r.receipts = []
    code = g._param_grad(r, _args(proof=True))
    check = r.receipts[-1]["check"]
    assert code == 3 and check["alone"]["qv"]["verdict"] == V.FAIL and check["failing"] == ["qv"]
    assert [row["h"] for row in check["alone"]["qv"]["rows"]] == [0.03]



# ------------------------------------------------------------------------------------- a pass must be earned
def test_a_dot_direction_count_under_one_is_refused_and_zero_pairs_never_pass(toy_door, capsys):
    """--dot-directions -1 ran no whole-state pair and --proof printed PASS over zero pairs on an adjoint whose
    vertical momentum was 3 per cent off (one direction: FAIL). A count under one is refused before anything runs,
    and a door that reads no pair does not pass."""
    for n in (-1, 0):
        with pytest.raises(g.GfsV17DoorError, match="--dot-directions"):
            g.refuse_words(argparse.Namespace(dot_directions=n), "adjoint-test")
    g.refuse_words(argparse.Namespace(dot_directions=1), "adjoint-test")
    r = toy_door("adjoint-test", ad_w=0.03)
    assert g._adjoint_test(r, _args(dot_directions=1, proof=True)) == 3
    for proof in (True, False):
        r = toy_door("adjoint-test", ad_w=0.03)
        code = g._adjoint_test(r, _args(dot_directions=-1, proof=proof))
        check = r.receipts[-1]["check"]
        assert code == 3 and check["verdict"] == "FAIL" and check["parts"]["dot"] == "FAIL"
        assert check["offered"] is False and check["whole_state_transpose"]["pass"] is False
    assert "zero comparisons are not a check" in capsys.readouterr().out
    from woof.hex.ad import gfs_v17_verdict as V
    from woof.hex import ad_doors as D
    assert V.dot_verdict([], D.load_table())["pass"] is False


def _pg_case(reported, true):
    class Op:
        def ad_step(self, *a):
            return None

    class Win:
        physics_op = Op()
        ext_tables = [dict.fromkeys(true, 1.0)]

    class R:
        window, steps, dt, column, precision, check_precision, door = Win(), 1, 1.0, None, "f64", "f32", "param-grad"

        def forward(self):
            return {"j": 100.0}

        def check_base(self, jf, j0, xN, **kw):
            self.f64_parity = {"within": True} if getattr(self, "check_precision", "f32") == "f64" else None
            return j0, xN

        def adjoint(self, seed):
            self.window.physics_op.ad_step(0, {"d" + k: v for k, v in reported.items()}, None, 1.0)

        def receipt(self, extra):
            self.doc = json.loads(json.dumps(extra, default=str))

    def forward_scaled(r, alpha, only=None):
        names = list(true) if only is None else ([only] if isinstance(only, str) else list(only))
        delta = alpha - 1.0
        return {"j": 100.0 + sum(true[f] * delta + delta * delta for f in names)}
    return R(), forward_scaled


def test_param_grad_offers_only_multipliers_checked_alone(monkeypatch, capsys):
    """Four multipliers were checked alone and every other one offered: qc 3 per cent too large and qr 3 per cent
    too small cancelled in the together ladder and --proof printed PASS. A multiplier not checked alone is now not
    offered (named, with why); --check-all checks each one alone and fails qc and qr by name."""
    true = dict.fromkeys(g.PARAMS, 0.0)
    true.update(zip(g.PARAMS[:6], [10.0, 9.0, 8.0, 7.0, 1.0, 1.0]))
    reported = {**true, "qc": 1.03, "qr": 0.97}
    for proof in (False, True):
        r, fs = _pg_case(reported, true)
        with monkeypatch.context() as m:
            m.setattr(g, "region_weights", lambda *a: (None, "toy", [0]))
            m.setattr(g, "_jfun", lambda *a, **k: (lambda x: x["j"]))
            m.setattr(g, "metric_seed", lambda *a, **k: {"j": 1.0})
            m.setattr(g, "tendency_dot", lambda a, b: a * b)
            m.setattr(g, "_forward_scaled", fs)
            code = g._param_grad(r, _args(proof=proof))
        offered = r.doc["params"]["gradient"]
        assert "qc" not in offered and "qr" not in offered and set(offered) == {"theta", "u", "v", "qv"}
        assert set(r.doc["params"]["not_offered"]) == set(g.PARAMS) - {"theta", "u", "v", "qv"}
        assert "not checked alone" in r.doc["params"]["not_offered"]["qc"]["why"]
        assert r.doc["check"]["moved_together"] == ["theta", "u", "v", "qv"] and code == 0
        assert "dJ/d(alpha_qc) is NOT OFFERED" in capsys.readouterr().out
        r, fs = _pg_case(reported, true)
        with monkeypatch.context() as m:
            m.setattr(g, "region_weights", lambda *a: (None, "toy", [0]))
            m.setattr(g, "_jfun", lambda *a, **k: (lambda x: x["j"]))
            m.setattr(g, "metric_seed", lambda *a, **k: {"j": 1.0})
            m.setattr(g, "tendency_dot", lambda a, b: a * b)
            m.setattr(g, "_forward_scaled", fs)
            code = g._param_grad(r, _args(proof=proof, check_all=True))
        check = r.doc["check"]
        assert code == 3 and check["verdict"] == "FAIL" and sorted(check["failing"]) == ["qc", "qr"]
        assert set(check["alone"]) == {"theta", "u", "v", "qv", "qc", "qr"}   # every multiplier with a gradient
    capsys.readouterr()
    # nothing to check is not a pass
    from woof.hex.ad import gfs_v17_verdict as V
    assert V.multipliers_overall({})[0] == V.NOT_JUDGEABLE
    with pytest.raises(g.GfsV17DoorError, match="--check-all"):
        g.refuse_words(argparse.Namespace(check_all=True), "adjoint-test")
    g.refuse_words(argparse.Namespace(check_all=True), "param-grad")


def test_a_coarse_range_does_not_override_finer_sizes_resolved_outside_the_bar():
    """J(x) = x (1.03 - 0.03 exp(-(x / eps)^2)) + q x^2: the slope at 0 is 1 and the derivative supplied is 1.03.
    With eps 1e-3 the second-order range at large h printed PASS while every resolved size from 3e-4 down read
    0.971; with eps 3e-6 a coarse agreement (AGREES, or PASS with the quadratic) was offered over a finest size
    reading 0.974. Finer sizes resolved outside the bar now fail (converging) or are not judgeable (one size), and a
    right derivative still passes."""
    import math
    from woof.hex.ad import gfs_v17_verdict as V
    sizes = V.ladder_sizes(1, 1.03, 1e-15)[0]
    got = {}
    for eps, quad in [(1e-3, 1.0), (3e-6, 0.0), (3e-6, 1.0)]:
        def f(x, eps=eps, quad=quad):
            return x * (1.03 - 0.03 * math.exp(-(x / eps) ** 2)) + quad * x * x
        for proof in (False, True):
            got[eps, quad, proof] = V.centred_ladder(f, 0.0, 1.03, sizes, 1e-15, 0.01, proof=proof)
    for key, out in got.items():
        assert out["verdict"] not in V.OFFERED, (key, out["verdict"], out["reason"])
        if key != (3e-6, 0.0, True):        # --proof never offers first-order agreement, contradicted or not
            assert "finer size" in out["reason"] and "contradicted" in out["reason"], (key, out["reason"])
    assert got[1e-3, 1.0, False]["verdict"] == V.FAIL and "converges outside the bar" in got[1e-3, 1.0, False]["reason"]
    # the same forwards with the right slope pass; a size whose rounding share is over the bar never counts
    right = V.centred_ladder(lambda x: x + x * x, 0.0, 1.0, sizes, 1e-15, 0.01)
    assert right["verdict"] == V.PASS
    noisy = V.centred_ladder(lambda x: x * (1.03 - 0.03 * math.exp(-(x / 3e-6) ** 2)) + x * x, 0.0, 1.03, sizes,
                             1e-7, 0.01)
    assert noisy["verdict"] == V.PASS            # 1e-6 * 1.03 * 0.01 < 1e-7: the finest size is not resolved


class _BadFields(Toy):
    """A tangent whose vapour is 3 per cent too large, and an adjoint whose dry density is 3 per cent too large:
    neither moves the door's theta check."""

    def tangent(self, x, d):
        tl = super().tangent(x, d)
        tl["scalars"] = tl["scalars"] * 1.03
        return tl

    def adjoint(self, x, w):
        out = super().adjoint(x, w)
        out["rho"] = out["rho"] * 1.03
        return out


def test_every_field_a_door_writes_is_checked_itself_or_left_out(toy_door, monkeypatch, tmp_path, capsys):
    """The tangent wrote five fields under one theta check: a 3 per cent wrong qv_tl was written under --proof PASS;
    so was a 3 per cent wrong dJ_drho from sensitivity. The tangent checks each field it writes on the same forwards;
    sensitivity writes the fields it did not check apart (sensitivity.UNCHECKED.nc) and with --check-all checks
    each one along itself."""
    from woof.hex import ad_doors as D
    written = {}

    def save(path, fields, attrs, coords=None):
        import re
        p = Path(path)
        name = re.sub(r"\.[^.]+\.tmp(?=\.nc$)", "", p.name.lstrip("."))
        written[name] = sorted(fields)
        p.write_bytes(b"nc")
    monkeypatch.setattr(D, "write_mesh_fields", save)
    for proof in (True, False):
        r = FakeRun(_BadFields(), "tangent", tmp_path)
        forwards = []
        code = g._tangent(r, _args(proof=proof))
        check = r.receipts[-1]["check"]
        assert check["fields"]["qv_tl"]["verdict"] == "FAIL" and code == 3 and check["offered"] is False
        assert not (tmp_path / "tangent.nc").exists() and (tmp_path / "tangent.FAILED-CHECK.nc").is_file()
        assert r.forwards == 2 * len(check["taylor"]["rows"])          # the fields ride on the same forwards
        for p in tmp_path.glob("tangent*.nc"):
            p.unlink()
        written.clear()
    r = FakeRun(Toy(), "tangent", tmp_path)
    assert g._tangent(r, _args()) == 0
    fields = r.receipts[-1]["check"]["fields"]
    # the toy's vapour is linear along the bump: no second-order range, so first-order agreement (offered)
    assert fields["qv_tl"]["verdict"] == "AGREES TO FIRST ORDER" and fields["theta_m_tl"]["verdict"] == "PASS"
    assert written["tangent.nc"] == ["qv_tl", "theta_m_tl"]             # the toy's bump leaves rho, rho_u, rho_w zero
    assert fields["rho_tl"]["checked"] is False and "zero" in fields["rho_tl"]["reason"]
    written.clear()
    for p in tmp_path.glob("*.nc"):
        p.unlink()
    for proof in (True, False):
        # Default sensitivity now checks secondary fields too: a 3 % wrong dJ_drho FAILS with or without --check-all.
        r = FakeRun(_BadFields(), "sensitivity", tmp_path)
        code = g._sensitivity(r, _args(proof=proof))
        check = r.receipts[-1]["check"]
        assert code == 3 and check["fields"]["dJ_drho"]["verdict"] == "FAIL" and check["offered"] is False
        assert not (tmp_path / "sensitivity.nc").exists()
        written.clear()
        for p in tmp_path.glob("*.nc"):
            p.unlink()
        r = FakeRun(_BadFields(), "sensitivity", tmp_path)
        code = g._sensitivity(r, _args(proof=proof, check_all=True))
        check = r.receipts[-1]["check"]
        assert code == 3 and check["fields"]["dJ_drho"]["verdict"] == "FAIL" and check["offered"] is False
        assert not (tmp_path / "sensitivity.nc").exists()
        written.clear()
        for p in tmp_path.glob("*.nc"):
            p.unlink()
    # Clean CoupledToy: --proof implies --check-all and offers all 5 fields on PASS.
    r = FakeRun(CoupledToy(), "sensitivity", tmp_path)
    assert g._sensitivity(r, _args(proof=True)) == 0
    assert r.receipts[-1]["check"]["verdict"] == "PASS"
    assert written["sensitivity.nc"] == ["dJ_dqv", "dJ_drho", "dJ_drho_u", "dJ_drho_w", "dJ_dtheta_m"]
    written.clear()
    for p in tmp_path.glob("*.nc"):
        p.unlink()
    # Uncoupled Toy: zero-gradient fields are NOT JUDGEABLE (never silently dropped) and exit nonzero.
    r = FakeRun(Toy(), "sensitivity", tmp_path)
    assert g._sensitivity(r, _args(proof=True, check_all=True)) == 4
    assert r.receipts[-1]["check"]["fields"]["dJ_drho"]["verdict"] == "PASS"
    assert r.receipts[-1]["check"]["fields"]["dJ_dqv"]["verdict"] == "NOT JUDGEABLE"
    assert "zero" in r.receipts[-1]["check"]["fields"]["dJ_dqv"]["reason"]
    assert not (tmp_path / "sensitivity.nc").exists()
    capsys.readouterr()


class _ShadowRun(FakeRun):
    """--check-precision f64 on a toy: the comparison forward is a shadow model, ``off`` the fraction its theta map
    differs from the window's; the window's tangent is ``tl_only`` off."""
    check_base = g.Run.check_base

    def __init__(self, out, off, tl_only):
        super().__init__(Toy(tl_only=tl_only), "tangent", out)
        self.off, self._f64_xN, self.check_precision, self.f64_parity = off, None, "f64", None
        self.window = argparse.Namespace(x0=self.x0)

    def f64_shadow(self):
        return self

    def stage(self, *a):
        pass

    def forward_from(self, x, *a, **k):
        y = self.toy.forward(x)
        y["rho_theta"] = y["rho_theta"] * (1.0 + self.off)
        return y

    def nudged(self, d, h):
        self.forwards += 1
        return self.forward_from(self.start_of(d, h))


def test_a_binary64_comparison_forward_must_match_the_window_base_first(toy_door, tmp_path, capsys):
    """A binary64 shadow whose theta map was 3 per cent off validated its own 3 per cent wrong tangent of the real
    forward under --proof PASS, with the base discrepancy (0.03) recorded and not judged. The base must now match
    within the documented parity or no comparison runs and the check is NOT JUDGEABLE; a shadow that is the
    window's model is judged as before."""
    r = _ShadowRun(tmp_path, off=0.03, tl_only=0.03)
    code = g._tangent(r, _args(proof=True))
    check = r.receipts[-1]["check"]
    assert code == 4 and check["verdict"] == "NOT JUDGEABLE" and check["offered"] is False
    assert r.f64_parity["within"] is False and r.f64_parity["roundings"] > 1e4 and r.forwards == 0
    assert "no comparison against it judges the window's derivative" in check["taylor"]["reason"]
    assert "or rounding alone moves this measure by as much" in check["taylor"]["reason"]
    assert not (tmp_path / "tangent.nc").exists()
    r = _ShadowRun(tmp_path, off=0.0, tl_only=0.03)
    assert g._tangent(r, _args(proof=True)) == 3 and r.f64_parity["within"] is True
    for p in tmp_path.glob("*.nc"):
        p.unlink()
    r = _ShadowRun(tmp_path, off=0.0, tl_only=0.0)
    assert g._tangent(r, _args(proof=True)) == 0 and r.f64_parity["roundings"] == 0.0
    capsys.readouterr()


#: The 120 km two-step tangent (x1.40962, 55 levels, GFS 2024-05-21 00Z), each ladder from its run's own receipt: J0,
#: the derivative, the noise floor, and the forwards J(x0 + h d), J(x0 - h d) at h = 10**(-k/2), k = 0..9. "main" is
#: the door's theta measure; the rest are the fields the door writes. 0.7.0: hex f616f9296; 0.7.1: hex fe3900efb.
TANGENT_070 = {
    'main': {'j0': 390.4146857502482, 'D': 0.04845263778993797, 'floor': 3.0736670987372623e-06,
        'up': [390.4635044288987, 390.43003848787015, 390.4195303906341, 390.4162161449457, 390.415168452188, 390.4148370800555, 390.4147324851087, 390.4146992549151, 390.4146902242655, 390.4146856296444],
        'down': [390.3665328250483, 390.3993925031513, 390.4098328907601, 390.4131456923166, 390.41419986104466, 390.4145313781855, 390.41463603450666, 390.41466938295383, 390.4146797916928, 390.4146830940918]},
    'qv_tl': {'j0': 724.6928160471082, 'D': 0.9999999999999999, 'floor': 1.735665136948228e-05,
        'up': [724.6182179146347, 724.7374421080503, 724.6282372172677, 724.7057479393588, 724.7019266096081, 724.6947339202213, 724.6938814857173, 724.6931326850693, 724.6928996245683, 724.69283633751],
        'down': [724.9684407066777, 724.8601599221731, 724.8830569882645, 724.7053052049513, 724.7117110866815, 724.6896774569539, 724.6918848631487, 724.6925649362126, 724.69275701163, 724.6928422055764]},
    'rho_tl': {'j0': -716.4062513255888, 'D': 1.0, 'floor': 8.04870796855539e-06,
        'up': [-715.4123201331413, -716.0911082339231, -716.306483359637, -716.3747427133003, -716.3962840057617, -716.403107147372, -716.4052523438588, -716.4059369149827, -716.4061513301282, -716.406223537393],
        'down': [-717.4044455929209, -716.7214901527491, -716.5056533316117, -716.4377975582045, -716.4161890231769, -716.4094170453984, -716.407253965036, -716.4065700023398, -716.4063537320544, -716.4062826941124]},
    'rho_u_tl': {'j0': 12.13648298344757, 'D': 1.0, 'floor': 2.590458052509348e-07,
        'up': [13.133996562810221, 12.451854583900888, 12.236096499735922, 12.168054580610104, 12.14647817027387, 12.139647030900536, 12.137482514028084, 12.13679856942181, 12.13658280024165, 12.136519312302976],
        'down': [11.1543093251829, 11.823215708909942, 12.037261808589218, 12.10510468567255, 12.12658489967532, 12.133320594103896, 12.135482432932507, 12.136166326278587, 12.136381711512566, 12.136445629478992]},
    'rho_w_tl': {'j0': -0.49109240994075454, 'D': 1.0, 'floor': 5.391273916188766e-08,
        'up': [0.4056771217143531, -0.200691265516048, -0.39759820960781017, -0.460093905035062, -0.4809588087730412, -0.4878186211190512, -0.49009712198828315, -0.4907707630161022, -0.4909910951655998, -0.4910807441611775],
        'down': [-1.390518374554683, -0.7700459962973799, -0.5706328521600572, -0.5168190132198877, -0.49814807476885953, -0.4942559498718467, -0.4920947500462126, -0.4914128217825893, -0.49118522084607263, -0.49111924748214025]},
    'theta_m_tl': {'j0': 81.34480631021736, 'D': 1.0, 'floor': 9.59439153046889e-06,
        'up': [82.34297977710717, 81.66086341648969, 81.4448361255201, 81.3764281351036, 81.35480223048536, 81.34797456964095, 81.34580681188943, 81.34512219046778, 81.34490458398176, 81.34483571273151],
        'down': [80.34291589948815, 81.02835600104306, 81.24478728226849, 81.31324105811657, 81.33480238604496, 81.34164304112934, 81.34380689253909, 81.34449022508191, 81.3447081763062, 81.34477870507513]},
}
TANGENT_071 = {
    'main': {'j0': 390.414650834219, 'D': 0.04845258436691263, 'floor': 3.0736667771823268e-06,
        'up': [390.4634708509395, 390.43000501781404, 390.41949682451803, 390.4161824416641, 390.4151349218527, 390.41480334416224, 390.4146987982595, 390.4146667595527, 390.41465550631665, 390.4146521867639],
        'down': [390.3664993110621, 390.39935883682324, 390.40979929828785, 390.41311219640687, 390.4141662310757, 390.41449782588063, 390.4146023256626, 390.41463592284464, 390.4146462914555, 390.41464977023844]},
    'qv_tl': {'j0': 724.7396542889751, 'D': 0.9999999999999999, 'floor': 1.7356627722620033e-05,
        'up': [724.6650384950914, 724.7843422759184, 724.6750717638733, 724.7525775271223, 724.7487483255019, 724.7415795412354, 724.740703196161, 724.739925410904, 724.7397372939212, 724.7396571929719],
        'down': [725.0151123972867, 724.9068845971988, 724.9298359179415, 724.7520583149494, 724.75853625683, 724.7364977946954, 724.738697597248, 724.73938548782, 724.7395795131506, 724.7396580270246]},
    'rho_tl': {'j0': -716.4043545454961, 'D': 1.0, 'floor': 8.048706149565987e-06,
        'up': [-715.4104210656658, -716.0892110944817, -716.3045851526927, -716.3728444709409, -716.3943859037953, -716.4012075576541, -716.4033532276856, -716.4040357252716, -716.4042545366656, -716.4043243159927],
        'down': [-717.4025481148688, -716.7195922252632, -716.503754767009, -716.4358992793696, -716.4142907123744, -716.4075179601837, -716.4053552149214, -716.4046708102691, -716.4044549127707, -716.4043839425854]},
    'rho_u_tl': {'j0': 12.1364314895205, 'D': 1.0, 'floor': 2.5904537892529333e-07,
        'up': [13.133941483432988, 12.451801813310746, 12.236044860762975, 12.168002724031368, 12.146426329088689, 12.139596037352847, 12.137431149889068, 12.136746986452897, 12.136531023038511, 12.136468112520275],
        'down': [11.154260203193655, 11.82316508657409, 12.03721086158165, 12.10505350569887, 12.12653319565064, 12.133269662795975, 12.135431206787349, 12.136114445394938, 12.13633054934469, 12.136394733674559]},
    'rho_w_tl': {'j0': -0.490906900884189, 'D': 1.0, 'floor': 5.391261126419522e-08,
        'up': [0.40586948893984454, -0.20049220948029167, -0.39740940464934466, -0.4599013698454742, -0.4807642870898816, -0.4876218102316725, -0.4899049420881164, -0.49057300141950183, -0.4908073797457948, -0.4908846632788457],
        'down': [-1.3903223200964974, -0.7698466565990703, -0.570430832588339, -0.5166237887537478, -0.4979526504100122, -0.4940617922212644, -0.4918992948628289, -0.4912142044652416, -0.4909937491828572, -0.49092402664252793]},
    'theta_m_tl': {'j0': 81.34480249912498, 'D': 0.9999999999999998, 'floor': 9.594389601139278e-06,
        'up': [82.34297545403483, 81.6608576796073, 81.44483037494153, 81.37642295056688, 81.35479699741693, 81.34797057718814, 81.34580238238124, 81.34511766915068, 81.34489983680189, 81.34483076131129],
        'down': [80.34291027655568, 81.02836216480053, 81.24478188654115, 81.31323644062685, 81.33479732647828, 81.34163871968167, 81.34380210183707, 81.34448508841002, 81.34470307863859, 81.34477355034278]},
}


def _judge(ladder: dict, scale: float = 1.0):
    """One of the receipts' ladders judged again by the door's verdict, against its derivative times ``scale``."""
    from woof.hex.ad import gfs_v17_verdict as V
    sizes = [10.0 ** (-k / 2) for k in range(10)]
    table = {**dict(zip(sizes, ladder["up"])), **{-h: v for h, v in zip(sizes, ladder["down"])}}
    return V.centred_ladder(lambda h: table[h], ladder["j0"], scale * ladder["D"], sizes, ladder["floor"], 1e-2)


def test_a_field_inside_the_house_band_that_nothing_resolved_contradicts_is_not_judgeable_and_a_wrong_one_fails():
    """THE BREAKAGE THIS PREVENTS: the 120 km tangent's rho_w_tl is the same derivative on 0.7.0 and 0.7.1 (rows equal
    to 0.1 % or better from h 1 to 3.2e-4). Its three sizes h 3.2e-3 to 3.2e-4 read inside the house's 2 % band on
    both, varying 1.90 % on 0.7.0 (a house first-order range: NOT JUDGEABLE) and 2.11 % on 0.7.1 (no range: the
    house's 'smooth somewhere', which the door said was FAIL). One field's FAIL fails the door, so the documented
    command exited 3 and withheld theta_m_tl and rho_tl, which agree to first order on both. Now: the 0.7.1 field
    is NOT JUDGEABLE, the 0.7.0 field reads as before, the door AGREES TO FIRST ORDER on both and exits 0 offering
    theta_m_tl and rho_tl, and the same forwards against a derivative off by 3 % or more still FAIL."""
    from woof.hex.ad import gfs_v17_verdict as V
    sizes = [10.0 ** (-k / 2) for k in range(10)]
    new = _judge(TANGENT_071["rho_w_tl"])
    assert new["outcome"] == "fail" and new["window"] is None
    assert new["verdict"] == V.NOT_JUDGEABLE, new["reason"]
    band = new["in_band"]
    assert (band["sizes"], band["h_largest"], band["h_smallest"]) == (3, sizes[5], sizes[7])
    assert 0.02 < band["spread"] < 0.022 and sorted(band["silent"]) == [sizes[9], sizes[8]]
    assert "1.018251" in new["reason"] and "not offered" in new["reason"]
    old = _judge(TANGENT_070["rho_w_tl"])
    assert old["outcome"] == "first-order" and old["verdict"] == V.NOT_JUDGEABLE, old["reason"]
    assert "first-order agreement only" in old["reason"]
    for run in (TANGENT_070, TANGENT_071):
        checks = {f: {"verdict": _judge(lad)["verdict"]} for f, lad in run.items() if f != "main"}
        assert {f: c["verdict"] for f, c in checks.items()} == {
            "qv_tl": V.NOT_JUDGEABLE, "rho_tl": V.AGREES, "rho_u_tl": V.NOT_JUDGEABLE, "rho_w_tl": V.NOT_JUDGEABLE,
            "theta_m_tl": V.AGREES}
        fields_verdict, offered, _ = V.multipliers_overall(checks)
        verdict = V.overall({"taylor": _judge(run["main"])["verdict"], "fields": fields_verdict})
        assert verdict == V.AGREES and V.EXIT[verdict] == 0 and sorted(offered) == ["rho_tl", "theta_m_tl"]
    # the same forwards against a derivative 3 % too large or too small, or 12 % small (its reading at the large
    # sizes): every resolved size is outside the band, so nothing is inside it to leave unsettled: FAIL
    for run in (TANGENT_070, TANGENT_071):
        for scale in (1.03, 1.0 / 1.03, 0.97, 1.0 / 1.12):
            doc = _judge(run["rho_w_tl"], scale)
            assert doc["verdict"] == V.FAIL, (scale, doc["reason"])


# ---- the branch-record judge (param-grad and adjoint-test --branch-judge), rebased from its first base

def _bj_args(**kw):
    """The door words of the tests below: --branch-judge on (it is off by default)."""
    return _args(branch_judge=True, **kw)

def test_branch_judge_is_refused_where_it_does_not_reach():
    """--branch-judge reaches adjoint-test and param-grad; tangent and sensitivity refuse it by name before
    anything runs (their checks read every field they write on the same forwards, which has no smooth-column
    form yet), and without the word no door asks a forward for its branch record."""
    assert g.BRANCH_JUDGE_DOORS == ("adjoint-test", "param-grad")
    for door in ("tangent", "sensitivity"):
        with pytest.raises(g.GfsV17DoorError, match="--branch-judge is a word of adjoint-test and param-grad"):
            g.refuse_words(_args(branch_judge=True), door)

class BranchToy:
    """100-column toy window that emits discrete forward branch records (+h vs -h) independently of any gradient.

    ``branch_cols`` jump discontinuously when perturbed (emulating samfdeepcnv / mp_tempo switches); ``record_branches``
    controls whether the forward actually logs those discrete switches (False proves the judge never uses mismatch);
    ``spoil_smooth`` spoils the tangent/adjoint on smooth columns (e.g. 0.03 = 3% wrong); ``spoil_branch_only`` spoils
    the tangent ONLY on ``branch_cols`` (proving branch-changing columns are reported as NOT JUDGED, never agreeing)."""

    def __init__(self, *, nc=100, branch_cols=(7, 42), jump=8.0, record_branches=True,
                 spoil_smooth=0.0, spoil_branch_only=0.0, scheme_map=None, f32=False):
        self.nc = int(nc)
        self.branch_cols = tuple(int(c) for c in branch_cols)
        self.jump = float(jump)
        self.record_branches = bool(record_branches)
        self.spoil_smooth = float(spoil_smooth)
        self.spoil_branch_only = float(spoil_branch_only)
        self.scheme_map = scheme_map or {}
        self.f32 = bool(f32)
        rng = np.random.default_rng(19)
        rho = 0.9 + 0.2 * rng.random((NZ, self.nc))
        x0 = {"rho": rho, "rho_theta": rho * (295.0 + 10.0 * rng.random((NZ, self.nc))),
              "rho_u": rng.standard_normal((NZ, self.nc)), "rho_w": 0.1 * rng.standard_normal((NZ + 1, self.nc)),
              "scalars": (2e-3 + 8e-3 * rng.random((NZ, self.nc)))[None]}
        self.x0 = {k: _f32(v) for k, v in x0.items()} if self.f32 else x0

    def _sign_vec(self, x):
        # 1 where rho_theta moved above x0 in level 0, else 0
        return (x["rho_theta"][0] > self.x0["rho_theta"][0]).astype(np.int32)

    def forward(self, x, branch_record=None):
        rt, s = x["rho_theta"], x["scalars"]
        out = {"rho": x["rho"].copy(), "rho_w": x["rho_w"].copy(),
               "rho_theta": rt + A * rt * rt / S, "rho_u": x["rho_u"] + B * np.sin(x["rho_u"]),
               "scalars": s * (1.0 + C * rt / S)[None]}
        sig = self._sign_vec(x)
        if self.branch_cols and self.jump:
            bmask = np.zeros(self.nc, dtype=bool)
            bmask[list(self.branch_cols)] = True
            delta = np.where(bmask & (sig > 0), self.jump, np.where(bmask & (x["rho_theta"][0] < self.x0["rho_theta"][0]), -self.jump, 0.0))
            out["rho_theta"] = out["rho_theta"] + x["rho"] * delta[None, :]
        if branch_record is not None:
            ktop = np.full(self.nc, 20, dtype=np.int32)
            tempo_br = np.full((1, self.nc), 100, dtype=np.uint64)
            kpbl = np.full(self.nc, 8, dtype=np.int32)
            fct_tke = np.zeros((NZ, self.nc), dtype=np.bool_)
            if self.record_branches and self.branch_cols:
                for c in self.branch_cols:
                    # Only flip when perturbed away from x0
                    if x["rho_theta"][0, c] > self.x0["rho_theta"][0, c]:
                        tag = self.scheme_map.get(c, "samfdeepcnv")
                        if tag == "mp_tempo":
                            tempo_br[0, c] = np.uint64(201)
                        elif tag == "satmedmfvdifq":
                            kpbl[c] = 11
                        elif tag == "fct_floor_sgs_tke":
                            fct_tke[0, c] = True
                        else:
                            ktop[c] = 28
            branch_record.set_array(1, "samfdeepcnv", "ktop", ktop)
            branch_record.set_array(1, "mp_tempo", "branches", tempo_br)
            branch_record.set_array(1, "satmedmfvdifq", "kpbl", kpbl)
            from woof.hex.ad import gfs_v17_branches as BR
            branch_record.set_array(0, "mpas_dycore", "fct_floor_sgs_tke", BR.pack_level_mask(fct_tke))
        if self.f32:
            out = {k: _f32(v) for k, v in out.items()}
        return out

    def _col_scale(self):
        sc = np.full(self.nc, 1.0 + self.spoil_smooth, dtype=np.float64)
        if self.spoil_branch_only and self.branch_cols:
            sc[list(self.branch_cols)] = 1.0 + self.spoil_branch_only
        return sc

    def tangent(self, x, d):
        rt, s = x["rho_theta"], x["scalars"]
        k = self._col_scale()[None, :]
        return {"rho": d["rho"].copy(), "rho_w": d["rho_w"].copy(),
                "rho_theta": k * d["rho_theta"] * (1.0 + 2.0 * A * rt / S),
                "rho_u": d["rho_u"] * (1.0 + B * np.cos(x["rho_u"])),
                "scalars": d["scalars"] * (1.0 + C * rt / S)[None] + s * (C * d["rho_theta"] / S)[None]}

    def adjoint(self, x, w):
        rt, s = x["rho_theta"], x["scalars"]
        k = self._col_scale()[None, :]
        return {"rho": w["rho"].copy(), "rho_w": w["rho_w"].copy(),
                "rho_theta": k * w["rho_theta"] * (1.0 + 2.0 * A * rt / S) + np.sum(w["scalars"] * s, axis=0) * C / S,
                "rho_u": w["rho_u"] * (1.0 + B * np.cos(x["rho_u"])),
                "scalars": w["scalars"] * (1.0 + C * rt / S)[None]}

class BranchFakeRun(FakeRun):
    def __init__(self, toy: BranchToy, door: str, out: Path):
        self.toy, self.door, self.out = toy, door, out
        self.x0 = toy.x0
        self.precision = "f32" if toy.f32 else "f64"
        self.check_precision = "f32"
        self.levels, self.steps, self.dt, self.column = NZ, 2, 720.0, None
        self.cells = toy.nc
        self.mesh = {"mesh": "branch_toy"}
        self.geometry = {}
        self.case = {"start_time": datetime(2024, 5, 21)}
        self.receipts = []
        self.forwards = 0

    def nudged(self, d, h, branch_record=None):
        self.forwards += 1
        return self.toy.forward(self.start_of(d, h), branch_record=branch_record)

def _run_branch_door(monkeypatch, tmp_path, toy: BranchToy, door: str, **kw):
    from woof.hex import ad_doors as D
    w = np.ones(toy.nc, dtype=np.float64)
    d = {k: np.zeros_like(v, dtype=np.float64) for k, v in toy.x0.items()}
    d["rho_theta"] = toy.x0["rho"].astype(np.float64) * 1.0
    monkeypatch.setattr(g, "region_weights", lambda run, args, _door: (w, "branch toy", list(range(NZ))))
    monkeypatch.setattr(g, "direction_bump", lambda run, args: (d, {"at": "0,0"}))
    monkeypatch.setattr(D, "write_mesh_fields", lambda path, *a, **k: Path(path).write_text("fields\n"))
    monkeypatch.setattr(D, "mesh_coordinates", lambda geom: {})
    Path(tmp_path).mkdir(parents=True, exist_ok=True)
    r = BranchFakeRun(toy, door, tmp_path)
    code = {"adjoint-test": g._adjoint_test, "tangent": g._tangent, "sensitivity": g._sensitivity}[door](r, _bj_args(**kw))
    return code, r.receipts[-1], r

def test_branch_record_capture_phase1_dycore_tempo_and_diff():
    """Unit test of gfs_v17_branches: Phase-1 switches, dycore fct_floor, TEMPO logs/clamp, diff and suffix select."""
    from woof.hex.ad import gfs_v17_branches as BR
    from woof.hex.ad import gfs_v17_verdict as V

    ncol, nlev = 20, 4
    rp, rm = BR.BranchRecord(ncol), BR.BranchRecord(ncol)
    # Phase-1 chunk (two chunks of 10)
    for rec, flip in ((rp, True), (rm, False)):
        for c0 in (0, 10):
            sl = slice(c0, c0 + 10)
            ktop = np.full(10, 15, dtype=np.int32)
            kbot = np.full(10, 5, dtype=np.int32)
            cnv = np.zeros(10, dtype=np.int32)
            kpbl = np.full(10, 6, dtype=np.int32)
            cldwrk = np.zeros(10, dtype=np.float64)
            rb = np.ones(10, dtype=np.float64)
            if flip and c0 == 0:
                ktop[2] = 22
                cnv[2] = 1
                cldwrk[2] = 120.0
                kpbl[5] = 7
                rb[8] = -0.1
            rec.record_phase1_chunk(1, sl, ncol, {
                "vertical_index_at_cloud_top": ktop,
                "vertical_index_at_cloud_base": kbot,
                "flag_deep_convection": cnv,
                "vertical_index_at_top_of_atmosphere_boundary_layer": kpbl,
                "cloud_work_function": cldwrk,
                "bulk_richardson_number_over_land": rb,
            })
        sc = np.ones((2, nlev, ncol), dtype=np.float32)
        if flip:
            sc[1, 0, 14] = 0.0   # sgs_tke hits zero floor at cell 14
        rec.record_dycore_step(0, sc, ("qv", "sgs_tke"))
        br_tile = np.zeros((4, 10), dtype=np.uint32)
        il_tile = np.zeros((2, 10), dtype=np.int32)
        br_tile2 = np.zeros((4, 10), dtype=np.uint32)
        il_tile2 = np.zeros((2, 10), dtype=np.int32)
        if flip:
            br_tile2[1, 3] = 1   # cell 13 flips TEMPO branch
        inside = np.ones((nlev, ncol), dtype=np.bool_)
        rec.record_tempo_step(1, {
            "logs": [[{"br": br_tile, "il": il_tile}, {"br": br_tile2, "il": il_tile2}]],
            "inside": inside,
        }, ncol, tile=10)

    d = BR.diff_records(rp, rm, np.arange(ncol))
    assert d["changed_cells"] == [2, 5, 8, 13, 14]
    assert d["by_scheme"]["samfdeepcnv"]["cells"] == [2]
    assert set(d["by_scheme"]["samfdeepcnv"]["by_switch"]) == {"ktop", "flag_deep_convection", "cloud_work_function_pos"}
    assert d["by_scheme"]["satmedmfvdifq"]["cells"] == [5]
    assert d["by_scheme"]["surface"]["cells"] == [8]
    assert d["by_scheme"]["mp_tempo"]["cells"] == [13]
    assert d["by_scheme"]["mpas_dycore"]["by_switch"]["fct_floor_sgs_tke"]["cells"] == [14]

    # Union keeps ALL sizes without discarding leading sizes to sneak under 5%
    d_big = dict(d, changed_local_mask=np.arange(ncol) < 4, changed_cells=[0, 1, 2, 3], changed_count=4, changed_fraction=0.2)
    d_sm = dict(d, changed_local_mask=np.arange(ncol) == 2, changed_cells=[2], changed_count=1, changed_fraction=0.05,
                by_scheme={"samfdeepcnv": {"count": 1, "cells": [2], "by_switch": {"ktop": {"count": 1, "cells": [2], "by_step": {"1": 1}}}}})
    i0, merged = V.select_branch_set_aside([(0.3, d_big), (0.1, d_sm), (0.03, d_sm)], np.arange(ncol))
    assert i0 == 0 and merged["changed_cells"] == [0, 1, 2, 3] and merged["changed_fraction"] == pytest.approx(0.2)
    assert len(merged["by_size"]) == 3

def test_branch_record_only_never_uses_gradient_mismatch(monkeypatch, capsys, tmp_path):
    """Condition 1 & 2 & 3: columns are set aside ONLY by forward branch records, never by mismatch."""
    from woof.hex.ad import gfs_v17_verdict as V

    # (i) Forward records the 2 branch-changing columns (2% <= 5%): AGREES ON 98 OF 100 COLUMNS; 2 COLUMNS CHANGE BRANCH
    toy = BranchToy(nc=100, branch_cols=(7, 42), jump=5.0, record_branches=True,
                    scheme_map={7: "samfdeepcnv", 42: "mp_tempo"})
    code, doc, _ = _run_branch_door(monkeypatch, tmp_path / "rec", toy, "adjoint-test")
    out = capsys.readouterr().out
    chk = doc["check"]
    assert code == 0 and chk["offered"] is True and chk["pass"] is False
    assert chk["verdict"] == "AGREES ON 98 OF 100 COLUMNS; 2 COLUMNS CHANGE BRANCH"
    br = chk["taylor"]["branch_record"]
    assert br["set_aside_cells"] == [7, 42] and br["set_aside_not_judged"] is True
    assert br["by_scheme"]["samfdeepcnv"]["cells"] == [7]
    assert br["by_scheme"]["mp_tempo"]["cells"] == [42]
    assert abs(br["measure_weight_share"] - 0.02) < 1e-12
    assert "full_mesh" in chk["taylor"] and "smooth_columns" in chk["taylor"]
    assert "full-mesh vs smooth-columns" in out and "set-aside mesh cells (not judged): [7, 42]" in out

    # (ii) Exact same jump, NOT recorded in forward branch logs -> NEVER excused by mismatch!
    toy_unrec = BranchToy(nc=100, branch_cols=(7, 42), jump=5.0, record_branches=False)
    code2, doc2, _ = _run_branch_door(monkeypatch, tmp_path / "unrec", toy_unrec, "adjoint-test")
    assert code2 in (3, 4) and doc2["check"]["offered"] is False
    assert doc2["check"]["taylor"]["branch_record"]["set_aside_count"] == 0

@pytest.mark.parametrize("door", ("adjoint-test",))
@pytest.mark.parametrize("n_branch", (2, 8))
def test_anti_gaming_3pct_spoiled_tangent_must_still_fail(monkeypatch, tmp_path, door, n_branch):
    """Condition 4(a): a tangent spoiled by 3% on one path MUST STILL FAIL on the smooth columns, whether
    branch-changing columns are <= 5% or > 5%."""
    from woof.hex.ad import gfs_v17_verdict as V
    bcols = tuple(range(1, 1 + n_branch))
    toy = BranchToy(nc=100, branch_cols=bcols, jump=5.0, record_branches=True, spoil_smooth=0.03)
    code, doc, _ = _run_branch_door(monkeypatch, tmp_path, toy, door)
    assert code == 3 and doc["check"]["verdict"] == V.FAIL and doc["check"]["offered"] is False
    assert doc["check"]["taylor"]["smooth_columns"]["verdict"] == V.FAIL

def test_anti_gaming_spoiled_tangent_only_on_branch_columns_reported_not_judged(monkeypatch, capsys, tmp_path):
    """Condition 4(b): a spoiled tangent confined ONLY to branch-changing columns must be reported as NOT JUDGED
    there (never as agreeing on all M columns)."""
    bcols = (5, 19, 88)
    toy = BranchToy(nc=100, branch_cols=bcols, jump=0.0, record_branches=True, spoil_branch_only=4.0)
    code, doc, _ = _run_branch_door(monkeypatch, tmp_path, toy, "adjoint-test")
    out = capsys.readouterr().out
    chk = doc["check"]
    # Full mesh must NOT agree because the spoiled tangent on [5, 19, 88] shifts the full-mesh derivative by 12%
    assert chk["taylor"]["full_mesh"]["verdict"] not in ("PASS", "AGREES TO FIRST ORDER")
    # Smooth columns (97 of 100) agree; the 3 branch-changing columns are explicitly listed and marked NOT JUDGED
    assert chk["verdict"] == "AGREES ON 97 OF 100 COLUMNS; 3 COLUMNS CHANGE BRANCH"
    assert code == 0 and chk["offered"] is True
    br = chk["taylor"]["branch_record"]
    assert br["set_aside_cells"] == [5, 19, 88]
    assert br["set_aside_not_judged"] is True
    assert "NOT judged" in br["not_judged_note"]
    assert "NOT JUDGED" in out and "[5, 19, 88]" in out

@pytest.mark.parametrize("n_branch,scheme", ((6, "samfdeepcnv"), (50, "fct_floor_sgs_tke")))
def test_over_5pct_branch_changing_columns_reads_not_judgeable(monkeypatch, tmp_path, n_branch, scheme):
    """Condition 3 (> 5% rule): > 5% branch-changing columns (including 50% fct_floor_sgs_tke) -> NOT JUDGEABLE."""
    from woof.hex.ad import gfs_v17_verdict as V
    bcols = tuple(range(n_branch))
    smap = {c: scheme for c in bcols}
    toy = BranchToy(nc=100, branch_cols=bcols, jump=5.0, record_branches=True, scheme_map=smap)
    code, doc, _ = _run_branch_door(monkeypatch, tmp_path, toy, "adjoint-test")
    assert code == 4 and doc["check"]["verdict"] == V.NOT_JUDGEABLE and doc["check"]["offered"] is False
    assert doc["check"]["taylor"]["branch_record"]["set_aside_count"] == n_branch

def test_proof_flag_never_widened_by_branch_set_aside(monkeypatch, tmp_path):
    """--proof stays strictly PASS-only on full mesh even when <= 5% columns change branch."""
    toy = BranchToy(nc=100, branch_cols=(7, 42), jump=5.0, record_branches=True)
    code_def, doc_def, _ = _run_branch_door(monkeypatch, tmp_path / "def", toy, "adjoint-test", proof=False)
    code_prf, doc_prf, _ = _run_branch_door(monkeypatch, tmp_path / "prf", toy, "adjoint-test", proof=True)
    assert code_def == 0 and doc_def["check"]["verdict"] == "AGREES ON 98 OF 100 COLUMNS; 2 COLUMNS CHANGE BRANCH"
    assert code_prf in (3, 4) and doc_prf["check"]["offered"] is False
    assert "branch_record" in doc_prf["check"]["taylor"] and "smooth_columns" in doc_prf["check"]["taylor"]

def test_param_grad_branch_records_vapour_smooth_agrees_tke_not_judgeable_and_spoiled_fails(monkeypatch, capsys, tmp_path):
    """End-to-end _param_grad with forward branch records:
      - alpha_theta: 0% flips -> AGREES TO FIRST ORDER
      - alpha_qv: 3% samfdeepcnv/mp_tempo flips -> AGREES ON 97 OF 100 COLUMNS; 3 COLUMNS CHANGE BRANCH (offered!)
      - alpha_sgs_tke: 45% mpas_dycore.fct_floor_sgs_tke flips -> NOT JUDGEABLE (not offered, left out of together!)
      - Spoiling alpha_qv by 3% on smooth columns -> FAIL (exit 3)!"""
    from woof.hex.ad import gfs_v17_branches as BR
    from woof.hex.ad import gfs_v17_verdict as V

    nc = 100
    w = np.ones(nc, dtype=np.float64)
    rho = np.ones((NZ, nc), dtype=np.float64)
    x0 = {"rho": rho, "rho_theta": np.full((NZ, nc), 300.0), "rho_u": np.zeros((NZ, nc)),
          "rho_w": np.zeros((NZ + 1, nc)), "scalars": np.full((1, NZ, nc), 1e-3)}
    # Per-column true slopes (sum over 100 cols / 100 = global grad)
    col_true = {"theta": np.full(nc, -4.0e-2), "qv": np.full(nc, 6.0e-3), "sgs_tke": np.full(nc, 7.4e-3)}
    qv_flips = (3, 27, 61)
    tke_flips = tuple(range(45))

    def make_case(spoil_qv_smooth=0.0):
        class Op:
            def ad_step(self, k, atend, a_pool, dt):
                return None

        class Win:
            physics_op = Op()
            ext_tables = [{"theta": 1.0, "qv": 1.0, "sgs_tke": 1.0}]

        class R:
            window, out, steps, dt, column, precision, door, cells = Win(), tmp_path, 2, 720.0, None, "f32", "param-grad", nc
            check_precision = "f32"
            receipts = []

            def check_base(self, jf, j0, xN, **kw):
                return j0, xN

            def forward(self):
                return x0

            def adjoint(self, seed):
                # seed["rho_theta"] has weight 1/(NZ*nc) on active columns (0 on masked columns)
                w_col = np.sum(seed["rho_theta"], axis=0) * nc  # 1.0 on active cols, 0.0 on masked cols
                atend = {}
                for f in ("theta", "qv", "sgs_tke"):
                    scale = (1.0 + spoil_qv_smooth) if f == "qv" else 1.0
                    atend["d" + f] = float(np.mean(col_true[f] * w_col) * scale)
                return self.window.physics_op.ad_step(0, atend, None, self.dt)

            def receipt(self, extra):
                self.receipts.append(json.loads(json.dumps(extra, default=str)))

        def forward_scaled(r, alpha, only=None, branch_record=None):
            names = list(g.PARAMS) if only is None else ([only] if isinstance(only, str) else list(only))
            dh = alpha - 1.0
            dth = np.zeros(nc, dtype=np.float64)
            for f in ("theta", "qv", "sgs_tke"):
                if f in names:
                    dth += col_true[f] * dh
            if "qv" in names:
                for c in qv_flips:
                    dth[c] += 2.0e-3 * (1.0 if dh > 0 else -1.0)
            if "sgs_tke" in names:
                for c in tke_flips:
                    if dh > 0:
                        dth[c] -= 0.9 * col_true["sgs_tke"][c] * dh
            if branch_record is not None:
                ktop = np.full(nc, 18, dtype=np.int32)
                fct_tke = np.zeros((NZ, nc), dtype=np.bool_)
                if "qv" in names and dh > 0:
                    for c in qv_flips:
                        ktop[c] = 27
                if "sgs_tke" in names and dh > 0:
                    for c in tke_flips:
                        fct_tke[0, c] = True
                branch_record.set_array(1, "samfdeepcnv", "ktop", ktop)
                branch_record.set_array(0, "mpas_dycore", "fct_floor_sgs_tke", BR.pack_level_mask(fct_tke))
            out = {k: v.copy() for k, v in x0.items()}
            out["rho_theta"] = (300.0 + dth[None, :]) * rho
            return out

        return R(), forward_scaled

    monkeypatch.setattr(g, "region_weights", lambda run, args, door: (w, "toy 100", list(range(NZ))))
    monkeypatch.setattr(g, "tendency_dot", lambda a, b: a * b)

    # (a) Right gradient: theta AGREES, qv AGREES ON 97 OF 100 COLUMNS; 3 COLUMNS CHANGE BRANCH, sgs_tke NOT JUDGEABLE
    r, fsc = make_case(spoil_qv_smooth=0.0)
    monkeypatch.setattr(g, "_forward_scaled", fsc)
    code = g._param_grad(r, _bj_args())
    out = capsys.readouterr().out
    doc = r.receipts[-1]
    chk = doc["check"]
    assert chk["alone"]["theta"]["verdict"] == V.AGREES
    assert chk["alone"]["qv"]["verdict"] == "AGREES ON 97 OF 100 COLUMNS; 3 COLUMNS CHANGE BRANCH"
    assert chk["alone"]["qv"]["branch_record"]["set_aside_cells"] == list(qv_flips)
    assert chk["alone"]["sgs_tke"]["verdict"] == V.NOT_JUDGEABLE
    assert chk["alone"]["sgs_tke"]["branch_record"]["set_aside_count"] == 45
    assert chk["not_offered"] == ["sgs_tke"] and "sgs_tke" not in doc["params"]["gradient"]
    assert "qv" not in doc["params"]["gradient"] and "qv" in doc["params"]["smooth_only_gradient"]
    assert chk["alone"]["qv"]["pass"] is False and chk["alone"]["qv"]["offered"] is True and chk["alone"]["qv"]["smooth_only"] is True
    assert json.dumps(doc, allow_nan=False)
    assert code == 0 and chk["offered"] is True
    assert "full-mesh vs smooth-columns" in out

    # (b) Spoil qv by 3% on smooth columns -> MUST FAIL (exit 3)!
    r2, fsc2 = make_case(spoil_qv_smooth=0.03)
    monkeypatch.setattr(g, "_forward_scaled", fsc2)
    code2 = g._param_grad(r2, _bj_args())
    chk2 = r2.receipts[-1]["check"]
    assert code2 == 3 and chk2["alone"]["qv"]["verdict"] == V.FAIL and chk2["verdict"] == V.FAIL and chk2["offered"] is False

def test_full_mesh_cancellation_cannot_bypass_smooth_fail_or_5pct_cap():
    """Audit P1 #1: full-mesh agreement via cancellation must NEVER mask a 3% smooth FAIL or >5% cap, and
    spoilage confined to switched columns must NEVER yield unqualified AGREES TO FIRST ORDER."""
    from woof.hex.ad import gfs_v17_verdict as V

    # (a) 10/100 switched (10% > 5%), smooth derivative 3% too large, switched columns cancel in full mean -> FAIL
    hs = [0.3, 0.1, 0.03]
    d_full = 1.0
    d_sm = 0.9
    full_rows = [{"h": h, "dJ_plus": h * d_full, "dJ_minus": -h * d_full, "centred": d_full, "ratio": 1.0} for h in hs]
    # Smooth centred = d_sm / 1.03 (smooth derivative is 3% too large) -> steady ratio 0.9709 -> FAIL!
    cen_s = d_sm / 1.03
    sm_rows = [{"h": h, "dJ_plus": h * cen_s, "dJ_minus": -h * cen_s, "centred": cen_s, "ratio": cen_s / d_sm} for h in hs]
    br_10 = {"total_columns": 100, "smooth_count": 90, "changed_count": 10, "changed_fraction": 0.10,
             "changed_cells": list(range(10)), "by_scheme": {}, "by_size": [{"h": h, "changed_count": 10} for h in hs]}
    doc = V.branch_judged_multiplier(full_rows, sm_rows, br_10, measure_weight_share=0.10,
                                     deriv_full=d_full, deriv_smooth=d_sm, floor_smooth=1e-6, bar=1e-2)
    assert doc["verdict"] == V.FAIL and V.exit_code(doc["verdict"]) == 3 and not V.is_offered(doc["verdict"])

    # (b) 10/100 switched (10% > 5%), smooth exact, full mean cancels to 1.0 -> MUST read NOT JUDGEABLE (>5% cap)
    sm_exact = [{"h": h, "dJ_plus": h * d_sm, "dJ_minus": -h * d_sm, "centred": d_sm, "ratio": 1.0} for h in hs]
    doc_cap = V.branch_judged_multiplier(full_rows, sm_exact, br_10, measure_weight_share=0.10,
                                         deriv_full=d_full, deriv_smooth=d_sm, floor_smooth=1e-6, bar=1e-2)
    assert doc_cap["verdict"] == V.NOT_JUDGEABLE and V.exit_code(doc_cap["verdict"]) == 4

    # (c) 3/100 switched (3% <= 5%), spoilage confined to switched cols yet full mean stays inside 1% (1.002) ->
    # MUST return qualified AGREES ON 97 OF 100 COLUMNS (never unqualified AGREES TO FIRST ORDER)!
    br_3 = {"total_columns": 100, "smooth_count": 97, "changed_count": 3, "changed_fraction": 0.03,
            "changed_cells": [5, 19, 88], "by_scheme": {}, "by_size": [{"h": h, "changed_count": 3} for h in hs]}
    full_close = [{"h": h, "dJ_plus": h * 1.002 * d_full, "dJ_minus": -h * 1.002 * d_full,
                   "centred": 1.002 * d_full, "ratio": 1.002} for h in hs]
    doc_q = V.branch_judged_multiplier(full_close, sm_exact, br_3, measure_weight_share=0.03,
                                       deriv_full=d_full, deriv_smooth=d_sm, floor_smooth=1e-6, bar=1e-2)
    assert doc_q["verdict"] == "AGREES ON 97 OF 100 COLUMNS; 3 COLUMNS CHANGE BRANCH"
    assert doc_q["branch_record"]["smooth_only"] is True and doc_q["branch_record"]["set_aside_not_judged"] is True

def test_100pct_switched_tke_returns_not_judgeable_and_strict_json():
    """Audit P1 #2: 596/596 switched TKE (0 smooth columns) must return NOT JUDGEABLE (exit 4), NEVER smooth FAIL
    (exit 3), and serialize cleanly under strict JSON (allow_nan=False)."""
    from woof.hex.ad import gfs_v17_verdict as V

    g_tke = 7.425551e-03
    hs = [0.3, 0.1, 0.03]
    rats = [0.05, 0.032137, 0.131003]
    full_rows = [{"h": h, "dJ_plus": h * r * g_tke, "dJ_minus": -h * r * g_tke,
                  "centred": r * g_tke, "ratio": r} for h, r in zip(hs, rats)]
    br_all = {"total_columns": 596, "smooth_count": 0, "changed_count": 596, "changed_fraction": 1.0,
              "changed_cells": list(range(596)), "by_scheme": {"mpas_dycore": {"count": 596, "cells": list(range(596)),
              "by_switch": {"fct_floor_tke_edmf": {"count": 596, "cells": list(range(596)), "by_step": {"0": 596}}}}},
              "by_size": [{"h": h, "changed_count": 596} for h in hs]}
    doc = V.branch_judged_multiplier(full_rows, [], br_all, measure_weight_share=1.0,
                                     deriv_full=g_tke, deriv_smooth=0.0, floor_smooth=0.0, bar=1e-2,
                                     measure_value_share=1.0, measure_value_set_aside=390.4)
    assert doc["verdict"] == V.NOT_JUDGEABLE and V.exit_code(doc["verdict"]) == 4
    assert doc["smooth_columns"]["verdict"] == V.NOT_JUDGEABLE
    # Strict JSON check (allow_nan=False must succeed!)
    encoded = json.dumps(doc, allow_nan=False)
    assert "NaN" not in encoded and "Infinity" not in encoded

def test_disjoint_keys_missing_size_crh_0_vs_1_and_exact_tkeh_floor():
    """Audit P1 #3: disjoint keys and missing sizes must mark all columns changed (never 0 or silent fallback);
    crh_clamp distinguishes 0 vs 1; tkeh_floor uses exact 1e-9 (no spurious switch above 1e-9)."""
    from woof.hex.ad import gfs_v17_branches as BR

    cells = np.arange(10)
    # (a) Disjoint keys between +h and -h -> ALL 10 columns marked changed
    rp, rm = BR.BranchRecord(10), BR.BranchRecord(10)
    rp.set_array(0, "samfdeepcnv", "ktop", np.ones(10, dtype=np.int32))
    rm.set_array(0, "satmedmfvdifq", "kpbl", np.ones(10, dtype=np.int32))
    d = BR.diff_records(rp, rm, cells)
    assert d["changed_count"] == 10 and d["changed_fraction"] == 1.0

    # (b) crh_clamp distinguishes 0.0 vs 1.0; tkeh_floor uses exact <= 1e-9
    rp2, rm2 = BR.BranchRecord(10), BR.BranchRecord(10)
    crh_p = np.full((2, 10), 0.5)
    crh_m = np.full((2, 10), 0.5)
    crh_p[0, 3] = 0.0
    crh_m[0, 3] = 1.0   # flipped directly from lower clamp to upper clamp!
    tkeh_p = np.full((2, 10), 1.0e-9 + 0.5e-15)
    tkeh_m = np.full((2, 10), 1.0e-9 + 2.0e-15)   # BOTH strictly above 1e-9 -> NO floor switch!
    tkeh_p[0, 7] = 1.0e-9   # exactly on floor
    tkeh_m[0, 7] = 1.0e-9 + 1e-12   # above floor -> real switch at cell 7
    rp2.record_phase1_chunk(0, slice(0, 10), 10, {"critical_relative_humidity": crh_p,
                                                   "vertical_turbulent_kinetic_energy_at_interface": tkeh_p})
    rm2.record_phase1_chunk(0, slice(0, 10), 10, {"critical_relative_humidity": crh_m,
                                                   "vertical_turbulent_kinetic_energy_at_interface": tkeh_m})
    d2 = BR.diff_records(rp2, rm2, cells)
    assert d2["changed_cells"] == [3, 7]
    assert d2["by_scheme"]["surface"]["by_switch"]["crh_clamp_lo"]["cells"] == [3]
    assert d2["by_scheme"]["surface"]["by_switch"]["crh_clamp_hi"]["cells"] == [3]
    assert d2["by_scheme"]["satmedmfvdifq"]["by_switch"]["tkeh_floor"]["cells"] == [7]

def test_strict_noise_floor_and_nonfinite_full_gap_rejected():
    """Audit P1 #5: residual >> floor_smooth must NOT be called explained, and NaN in full centred diff must yield
    gap_explained=False and NEVER exit 0."""
    from woof.hex.ad import gfs_v17_verdict as V

    hs = [0.3, 0.1, 0.03]
    br_2 = {"total_columns": 100, "smooth_count": 98, "changed_count": 2, "changed_fraction": 0.02,
            "changed_cells": [1, 2], "by_scheme": {}, "by_size": [{"h": h, "changed_count": 2} for h in hs]}
    # (a) Smooth ratio 1.005 (inside 1% bar) on f64 floor 1e-14 -> unexplained_J ~ 1e8 x floor -> NOT explained!
    d_full, d_sm = 1.0, 0.98
    full_rows = [{"h": h, "dJ_plus": h * 0.95, "dJ_minus": -h * 0.95, "centred": 0.95, "ratio": 0.95} for h in hs]
    sm_rows = [{"h": h, "dJ_plus": h * 1.005 * d_sm, "dJ_minus": -h * 1.005 * d_sm,
                "centred": 1.005 * d_sm, "ratio": 1.005} for h in hs]
    doc_big = V.branch_judged_multiplier(full_rows, sm_rows, br_2, measure_weight_share=0.02,
                                         deriv_full=d_full, deriv_smooth=d_sm, floor_smooth=1e-14, bar=1e-2)
    assert doc_big["branch_record"]["gap_explained"] is False
    assert doc_big["verdict"] == V.NOT_JUDGEABLE and V.exit_code(doc_big["verdict"]) == 4

    # (b) NaN in full-mesh centred diff while smooth rows are exact -> gap_explained=False, NEVER offered, strict JSON!
    full_nan = [{"h": h, "dJ_plus": float("nan"), "dJ_minus": float("nan"),
                 "centred": float("nan"), "ratio": float("nan")} for h in hs]
    sm_exact = [{"h": h, "dJ_plus": h * d_sm, "dJ_minus": -h * d_sm, "centred": d_sm, "ratio": 1.0} for h in hs]
    doc_nan = V.branch_judged_multiplier(full_nan, sm_exact, br_2, measure_weight_share=0.02,
                                         deriv_full=d_full, deriv_smooth=d_sm, floor_smooth=1e-6, bar=1e-2)
    assert doc_nan["branch_record"]["gap_explained"] is False
    assert doc_nan["verdict"] == V.NOT_JUDGEABLE and not V.is_offered(doc_nan["verdict"])
    assert json.dumps(doc_nan, allow_nan=False)

def test_recorder_off_and_full_mesh_preserve_exact_metric_value_including_zero_weight_nan(tmp_path):
    """Audit P1 #6: full-mesh J always uses exact metric_value (never dropping zero-weight NaN)."""
    from woof.hex.ad import gfs_v17_verdict as V

    toy = BranchToy(nc=10, branch_cols=(), jump=0.0, record_branches=False)
    w = np.ones(10, dtype=np.float64)
    w[9] = 0.0   # zero-weight cell!
    xN = toy.forward(toy.x0)
    jf = g._jfun("theta_m", w, list(range(NZ)))
    j0 = jf(xN)
    seed = g.metric_seed(xN, "theta_m", w, list(range(NZ)))
    d = {k: np.zeros_like(v, dtype=np.float64) for k, v in toy.x0.items()}
    d["rho_theta"] = toy.x0["rho"].astype(np.float64)
    tl = toy.tangent(toy.x0, d)
    slope = g.vdot(tl, seed)

    def state_with_zero_w_nan(h, branch_record=None):
        st = toy.forward(g.axpy(toy.x0, h, d), branch_record=branch_record)
        st["rho_theta"] = st["rho_theta"].copy()
        st["rho_theta"][0, 9] = float("nan")   # NaN in zero-weight cell!
        return st

    r = BranchFakeRun(toy, "tangent", tmp_path)
    ctx = {"w": w, "metric": "theta_m", "levels": list(range(NZ)), "column": None, "jf": jf,
           "state_at": state_with_zero_w_nan, "smooth_deriv": lambda s: g.vdot(tl, s)}
    # (a) Recorder-on: full-mesh J uses exact metric_value (propagates zero-weight NaN), sanitized to None in JSON
    out = g.ladder(r, _bj_args(), lambda h: jf(state_with_zero_w_nan(h)), j0, slope, seed, xN, 1e-2, 1.0, branch_ctx=ctx)
    assert out["rows"][0]["J_plus"] is None and not V.is_offered(out["verdict"])
    assert json.dumps(out, allow_nan=False)
    # (b) Recorder-off (state_at does not accept branch_record): exact untouched j_at path preserves zero-weight NaN
    ctx_off = {**ctx, "state_at": lambda h: state_with_zero_w_nan(h)}
    out_off = g.ladder(r, _bj_args(), lambda h: jf(state_with_zero_w_nan(h)), j0, slope, seed, xN, 1e-2, 1.0, branch_ctx=ctx_off)
    assert np.isnan(out_off["rows"][0]["J_plus"]) and not V.is_offered(out_off["verdict"])
    # (c) Missing branch record on ONE size while other sizes recorded: marks all cols changed (never restores full)
    toy_ok = BranchToy(nc=10, branch_cols=(), jump=0.0, record_branches=True)
    xN_ok = toy_ok.forward(toy_ok.x0)
    jf_ok = g._jfun("theta_m", np.ones(10), list(range(NZ)))
    seed_ok = g.metric_seed(xN_ok, "theta_m", np.ones(10), list(range(NZ)))
    tl_ok = toy_ok.tangent(toy_ok.x0, d)
    calls_n = [0]
    def state_missing_one(h, branch_record=None):
        calls_n[0] += 1
        # Drop branch_record on the last size pair only
        return toy_ok.forward(g.axpy(toy_ok.x0, h, d), branch_record=None if calls_n[0] >= 25 else branch_record)
    ctx_miss = {"w": np.ones(10), "metric": "theta_m", "levels": list(range(NZ)), "column": None, "jf": jf_ok,
                "state_at": state_missing_one, "smooth_deriv": lambda s: g.vdot(tl_ok, s)}
    out_miss = g.ladder(BranchFakeRun(toy_ok, "tangent", tmp_path), _bj_args(), lambda h: jf_ok(state_missing_one(h)),
                        jf_ok(xN_ok), g.vdot(tl_ok, seed_ok), seed_ok, xN_ok, 1e-2, 1.0, branch_ctx=ctx_miss)
    assert out_miss["verdict"] == V.NOT_JUDGEABLE and out_miss["branch_record"]["set_aside_count"] == 10

def test_multi_multiplier_disjoint_excluded_sets_use_union_and_cap():
    """Audit P1 #7: multipliers_overall takes the UNION of excluded columns across offered multipliers."""
    from woof.hex.ad import gfs_v17_verdict as V

    def sm_doc(cells, total=100):
        k = len(cells)
        return {"verdict": V.agrees_on_smooth(total - k, total, k),
                "branch_record": {"total_columns": total, "set_aside_cells": list(cells)}}

    # Disjoint 3% + 3% = 6% union (> 5%) -> NOT JUDGEABLE!
    v_over, _, _ = V.multipliers_overall({"theta": sm_doc([0, 1, 2]), "qv": sm_doc([3, 4, 5])})
    assert v_over == V.NOT_JUDGEABLE

    # Disjoint 2% + 2% without common-set recheck MUST NOT claim 96/100 unchecked -> NOT JUDGEABLE (v4 P1 #1)!
    v_disj, offered, _ = V.multipliers_overall({"theta": sm_doc([0, 1]), "qv": sm_doc([2, 3])})
    assert v_disj == V.NOT_JUDGEABLE and offered == ["theta", "qv"]
    # Identical 4% set checked on both multipliers cleanly returns AGREES ON 96 OF 100
    v_same, offered2, _ = V.multipliers_overall({"theta": sm_doc([0, 1, 2, 3]), "qv": sm_doc([0, 1, 2, 3])})
    assert v_same == "AGREES ON 96 OF 100 COLUMNS; 4 COLUMNS CHANGE BRANCH" and offered2 == ["theta", "qv"]

def test_measure_value_share_realised_slope_and_f64_forward_compat(capsys, tmp_path):
    """Audit P2 #8 & #9: measure J share printed/recorded, realized central slope used in gap analysis, and a
    forward_from without branch_record kwarg (f64_comparison style) works without TypeError."""
    from woof.hex.ad import gfs_v17_branches as BR
    from woof.hex.ad import gfs_v17_verdict as V

    # (a) Realized slope in _gap_analysis + measure_value_share in print_side_by_side
    full_rows = [{"h": 0.1, "dJ_plus": 0.105, "dJ_minus": -0.105, "centred": 1.05, "ratio": 1.0,
                  "central_derivative": 1.05},
                 {"h": 0.03, "dJ_plus": 0.0315, "dJ_minus": -0.0315, "centred": 1.05, "ratio": 1.0,
                  "central_derivative": 1.05}]
    sm_rows = [{"h": 0.1, "dJ_plus": 0.102, "dJ_minus": -0.102, "centred": 1.02, "ratio": 1.0,
                "central_derivative": 1.02},
               {"h": 0.03, "dJ_plus": 0.0306, "dJ_minus": -0.0306, "centred": 1.02, "ratio": 1.0,
                "central_derivative": 1.02}]
    br = {"total_columns": 100, "smooth_count": 98, "changed_count": 2, "changed_fraction": 0.02,
          "changed_cells": [1, 2], "by_scheme": {}, "by_size": [{"h": 0.1, "changed_count": 2}, {"h": 0.03, "changed_count": 2}]}
    doc = V.branch_judged_multiplier(full_rows, sm_rows, br, measure_weight_share=0.02,
                                     deriv_full=1.0, deriv_smooth=0.98, floor_smooth=1e-6, bar=1e-2,
                                     measure_value_share=0.021, measure_value_set_aside=6.3)
    assert all(r["realised_slope"] is True and r["smooth_gap"] == pytest.approx(0.0) for r in doc["branch_record"]["gap_by_size"])
    assert doc["branch_record"]["measure_value_share"] == pytest.approx(0.021)
    assert doc["branch_record"]["measure_value_set_aside"] == pytest.approx(6.3)
    V.print_side_by_side("param-grad", doc, label="alpha_qv")
    assert "measure J share=2.10%" in capsys.readouterr().out

    # (b) forward_from without branch_record kwarg (matching f64_comparison.py) never raises TypeError
    class ShadowWin:
        x0 = {"rho": np.ones((1, 2)), "rho_theta": np.ones((1, 2)), "rho_u": np.ones((1, 2)),
              "rho_w": np.ones((2, 2)), "scalars": np.ones((1, 1, 2))}
        def forward_from(self, x_start, nsteps, *, tendency_transform=None, cache_step0_phase1=False):
            return dict(x_start)

    class Phys:
        def forward_step(self, k, atm, scal, dt):
            return {}

    class DummyRun:
        window, physics, steps = ShadowWin(), Phys(), 2
        x0 = ShadowWin.x0
        def start_of(self, d, h):
            return dict(self.x0)
        def stage(self, name, t0):
            pass

    dr = DummyRun()
    end1 = g.Run.nudged(dr, {}, 0.1, branch_record=BR.BranchRecord())
    end2 = g._forward_scaled(dr, 1.1, only="qv", branch_record=BR.BranchRecord())
    assert "rho" in end1 and "rho" in end2

def test_v3_missing_chunk_field_not_treated_as_recorded_zero():
    """Audit v2 P1 #3: a chunk that omits a field must never look like recorded zeros in diff_records."""
    from woof.hex.ad import gfs_v17_branches as BR

    nc = 10
    cells = np.arange(nc, dtype=np.int64)
    # +h omits ktcon on chunk [0:5] and records [5:10]; -h records legitimate zeros on [0:5] and matching [5:10]
    rp, rm = BR.BranchRecord(nc), BR.BranchRecord(nc)
    rp.record_phase1_chunk(1, slice(0, 5), nc, {})
    rp.record_phase1_chunk(1, slice(5, 10), nc, {"vertical_index_at_cloud_top": np.full(5, 18, dtype=np.int32)})
    rm.record_phase1_chunk(1, slice(0, 5), nc, {"vertical_index_at_cloud_top": np.zeros(5, dtype=np.int32)})
    rm.record_phase1_chunk(1, slice(5, 10), nc, {"vertical_index_at_cloud_top": np.full(5, 18, dtype=np.int32)})
    d = BR.diff_records(rp, rm, cells)
    assert d["changed_count"] == 5 and d["changed_cells"] == [0, 1, 2, 3, 4]

    # When both sides legitimately record zeros on [0:5], 0 columns changed
    rp2 = BR.BranchRecord(nc)
    rp2.record_phase1_chunk(1, slice(0, 5), nc, {"vertical_index_at_cloud_top": np.zeros(5, dtype=np.int32)})
    rp2.record_phase1_chunk(1, slice(5, 10), nc, {"vertical_index_at_cloud_top": np.full(5, 18, dtype=np.int32)})
    d2 = BR.diff_records(rp2, rm, cells)
    assert d2["changed_count"] == 0

def test_v3_single_size_pass_window_cannot_establish_gap_explained():
    """Audit v2 P1 #5a: a 9-size PASS window ending at the smallest size with residuals 500x, 15.81x, 0.50x must NOT qualify."""
    from woof.hex.ad import gfs_v17_verdict as V

    sizes = [10.0 ** (-0.5 * i) for i in range(9)]   # 1.0 down to 1e-4 (9 sizes)
    floor_sm = 1.0e-9
    # Smooth J = 1.0 * h + c * h^3 so remainder is c * h^3 (exact slope 3 -> PASS on window ending at 1e-4)
    # At h=1e-3: 500x floor; at 10^-3.5: 15.81x floor; at 1e-4: 0.50x floor (ONLY ONE size <= floor!)
    c_one = 500.0
    sm_one = V.centred_ladder(lambda h: 300.0 + 1.0 * h + c_one * (h ** 3), 300.0, 1.0, sizes, floor_sm, 0.02)
    assert sm_one["verdict"] == V.PASS
    full_bad = V.centred_ladder(lambda h: 300.0 + (1.0 * h + 0.05 * (1.0 if h > 0 else -1.0)),
                                300.0, 1.0, sizes, floor_sm, 0.02)
    summary = {
        "total_columns": 100, "smooth_count": 98, "changed_count": 2, "changed_fraction": 0.02,
        "changed_cells": [3, 4], "by_scheme": {}, "by_size": [{"h": h, "changed_count": 2} for h in sizes],
    }
    doc_one = V.branch_judged_ladder(
        full_bad, sm_one, summary,
        measure_weight_share=0.02, deriv_full=1.0, deriv_smooth=1.0, floor_smooth=floor_sm, bar=0.02,
    )
    assert doc_one["branch_record"]["gap_explained"] is False
    assert doc_one["verdict"] == V.NOT_JUDGEABLE and V.exit_code(doc_one["verdict"]) == 4

    # With smaller cubic term where the last sizes are within floor (0.50x, 0.016x, 0.0005x), it cleanly qualifies
    c_two = 0.5
    sm_two = V.centred_ladder(lambda h: 300.0 + 1.0 * h + c_two * (h ** 3), 300.0, 1.0, sizes, floor_sm, 0.02)
    assert sm_two["verdict"] == V.PASS
    doc_two = V.branch_judged_ladder(
        full_bad, sm_two, summary,
        measure_weight_share=0.02, deriv_full=1.0, deriv_smooth=1.0, floor_smooth=floor_sm, bar=0.02,
    )
    assert doc_two["branch_record"]["gap_explained"] is True
    assert doc_two["verdict"] == "AGREES ON 98 OF 100 COLUMNS; 2 COLUMNS CHANGE BRANCH"

def test_v3_overflowed_full_gap_cannot_qualify():
    """Audit v2 P1 #5b: finite +1e308 and -1e308 overflowing on subtraction to Inf must NOT qualify."""
    from woof.hex.ad import gfs_v17_verdict as V

    hs = [0.3, 0.1, 0.03]
    full_rows = [
        {"h": h, "dJ_plus": 1e308, "dJ_minus": -1e308, "centred": 1e308, "ratio": 1.0}
        for h in hs
    ]
    smooth_rows = [
        {"h": h, "dJ_plus": h, "dJ_minus": -h, "centred": 1.0, "ratio": 1.0}
        for h in hs
    ]
    summary = {
        "total_columns": 100, "smooth_count": 98, "changed_count": 2, "changed_fraction": 0.02,
        "changed_cells": [1, 2], "by_scheme": {}, "by_size": [{"h": h, "changed_count": 2} for h in hs],
    }
    doc = V.branch_judged_multiplier(
        full_rows, smooth_rows, summary,
        measure_weight_share=0.02, deriv_full=-1e308, deriv_smooth=1.0, floor_smooth=1e-6, bar=0.02,
    )
    assert all(not r["finite"] for r in doc["branch_record"]["gap_by_size"])
    assert doc["branch_record"]["gap_explained"] is False
    assert doc["verdict"] == V.NOT_JUDGEABLE and V.exit_code(doc["verdict"]) == 4
    assert json.dumps(doc, allow_nan=False)

def test_v3_zero_smooth_signal_returns_not_judgeable_not_fail(monkeypatch, tmp_path):
    """Audit v2 P1 #6: 2 switched columns carrying 100% of derivative (0/0 on 98 smooth cols) reads NOT JUDGEABLE, not FAIL."""
    from woof.hex.ad import gfs_v17_branches as BR, gfs_v17_door as g, gfs_v17_verdict as V

    nc = 100
    w = np.ones(nc, dtype=np.float64)
    rho = np.ones((NZ, nc), dtype=np.float64)
    x0 = {"rho": rho, "rho_theta": 300.0 * rho, "rho_u": np.zeros((NZ, nc)),
          "rho_w": np.zeros((NZ + 1, nc)), "scalars": np.zeros((1, NZ, nc))}

    class ZeroSmoothRun:
        door = "tangent"
        precision = "f64"
        check_precision = "f32"
        column = None

        def check_base(self, jf, j0, xN, **kw):
            self.f64_parity = {"within": True} if getattr(self, "check_precision", "f32") == "f64" else None
            return j0, xN
        steps = 2
        dt = 600.0
        out = tmp_path
        mesh = {"mesh": "toy-zero-sm"}
        geometry = {"areaCell": w, "latCell": np.zeros(nc), "lonCell": np.zeros(nc),
                    "latEdge": np.zeros(nc), "lonEdge": np.zeros(nc)}
        cells = nc
        levels = NZ
        case = {"start_time": datetime(2025, 1, 1)}

        def __init__(self, *, spoil_smooth_move: float = 0.0):
            self.x0 = x0
            self.spoil_smooth_move = spoil_smooth_move

        def nudged(self, d, h, branch_record=None):
            dth = np.zeros(nc, dtype=np.float64)
            # Only switched cols [0, 1] move; smooth cols [2..99] have zero response unless spoiled
            dth[0] = 50.0 * h + (10.0 if h > 0 else -10.0)
            dth[1] = 50.0 * h + (10.0 if h > 0 else -10.0)
            if self.spoil_smooth_move:
                dth[2:] = self.spoil_smooth_move * h
            if branch_record is not None:
                ktop = np.full(nc, 15, dtype=np.int32)
                if h > 0:
                    ktop[[0, 1]] = 22
                branch_record.set_array(1, "samfdeepcnv", "ktop", ktop)
            out = {k: v.copy() for k, v in x0.items()}
            out["rho_theta"] = (300.0 + dth[None, :]) * rho
            return out

    jf = g._jfun("theta_m", w, list(range(NZ)))
    seed = g.metric_seed(x0, "theta_m", w, list(range(NZ)))
    # Tangent moves ONLY cols 0 and 1 -> smooth_deriv == 0.0
    tl_dth = np.zeros((NZ, nc), dtype=np.float64)
    tl_dth[:, [0, 1]] = 50.0
    tl = {"rho": np.zeros_like(rho), "rho_theta": tl_dth * rho, "rho_u": np.zeros((NZ, nc)),
          "rho_w": np.zeros((NZ + 1, nc)), "scalars": np.zeros((1, NZ, nc))}

    r0 = ZeroSmoothRun(spoil_smooth_move=0.0)
    ctx0 = {"w": w, "metric": "theta_m", "levels": list(range(NZ)), "column": None, "jf": jf,
            "state_at": lambda h, branch_record=None: r0.nudged({}, h, branch_record=branch_record),
            "smooth_deriv": lambda s_sm: g.vdot(tl, s_sm)}
    tay0 = g.ladder(r0, _bj_args(), lambda h: jf(r0.nudged({}, h)), jf(x0), g.vdot(tl, seed),
                    seed, x0, 0.02, 1.0, branch_ctx=ctx0)
    assert tay0["verdict"] == V.NOT_JUDGEABLE and V.exit_code(tay0["verdict"]) == 4
    assert json.dumps(tay0, allow_nan=False)

    # Anti-gaming: if smooth cols actually move while adjoint predicts 0.0, MUST FAIL (exit 3)!
    r_bad = ZeroSmoothRun(spoil_smooth_move=2.0)
    ctx_bad = {"w": w, "metric": "theta_m", "levels": list(range(NZ)), "column": None, "jf": jf,
               "state_at": lambda h, branch_record=None: r_bad.nudged({}, h, branch_record=branch_record),
               "smooth_deriv": lambda s_sm: g.vdot(tl, s_sm)}
    tay_bad = g.ladder(r_bad, _bj_args(), lambda h: jf(r_bad.nudged({}, h)), jf(x0), g.vdot(tl, seed),
                       seed, x0, 0.02, 1.0, branch_ctx=ctx_bad)
    assert tay_bad["verdict"] == V.FAIL and V.exit_code(tay_bad["verdict"]) == 3

    # Multiplier helper too
    hs = [0.3, 0.1, 0.03]
    full_r = [{"h": h, "dJ_plus": h + 1.0, "dJ_minus": -h - 1.0, "centred": 1.0 + 1.0 / h, "ratio": 1.0 + 1.0 / h} for h in hs]
    sm_r = [{"h": h, "dJ_plus": 0.0, "dJ_minus": 0.0, "centred": 0.0, "ratio": float("nan")} for h in hs]
    summary = {"total_columns": 100, "smooth_count": 98, "changed_count": 2, "changed_fraction": 0.02,
               "changed_cells": [0, 1], "by_scheme": {}, "by_size": [{"h": h, "changed_count": 2} for h in hs]}
    mdoc = V.branch_judged_multiplier(full_r, sm_r, summary, measure_weight_share=0.02,
                                      deriv_full=1.0, deriv_smooth=0.0, floor_smooth=1e-6, bar=0.02)
    assert mdoc["verdict"] == V.NOT_JUDGEABLE and V.exit_code(mdoc["verdict"]) == 4

def test_v3_print_side_by_side_nonfinite_zero_baseline_j_and_short_taylor(capsys, tmp_path):
    """Audit v2 P1 #7 (printing) + P2 #8 (zero baseline J + short --taylor realised slope)."""
    import math
    from woof.hex.ad import gfs_v17_door as g, gfs_v17_verdict as V

    # 1. print_side_by_side must NOT raise TypeError when shares are None
    doc_none = {
        "verdict": V.NOT_JUDGEABLE,
        "full_mesh": {"rows": [{"h": 0.1, "ratio": None}]},
        "smooth_columns": {"rows": [{"h": 0.1, "ratio": None}]},
        "branch_record": {
            "total_columns": 100, "smooth_columns": 98, "set_aside_count": 2,
            "set_aside_fraction": 0.02, "measure_weight_share": 0.02,
            "measure_value_share": None, "measure_derivative_share": None,
            "gap_by_size": [{"h": 0.1, "set_aside_gap_share": None, "unexplained_over_floor": None}],
            "by_size": [{"h": 0.1, "changed_count": 2}],
            "by_scheme": {},
        },
    }
    V.print_side_by_side("tangent", doc_none)
    printed = capsys.readouterr().out
    assert "measure J share=n/a" in printed and "deriv share=n/a" in printed

    # 2. Short --taylor ladder still attaches central_derivative and derivative_along_step before ValueError
    short_doc = V.centred_ladder(
        lambda h: 1.0 + 2.0 * h, 1.0, 2.0, [0.1, 0.03], 1e-6, 0.02,
        realised=lambda h: 1.95 * h,
    )
    assert short_doc["verdict"] == V.NOT_JUDGEABLE
    assert all(math.isclose(r["central_derivative"], 1.95) for r in short_doc["rows"])
    assert all(math.isclose(r["derivative_along_step"], 1.95) for r in short_doc["rows"])

    # 3. Zero baseline J sets measure_value_share = None (never 0.0)
    nc = 100
    w = np.ones(nc, dtype=np.float64)
    rho = np.ones((NZ, nc), dtype=np.float64)
    x0 = {"rho": rho, "rho_theta": np.zeros_like(rho), "rho_u": np.zeros((NZ, nc)),
          "rho_w": np.zeros((NZ + 1, nc)), "scalars": np.zeros((1, NZ, nc))}
    jf = g._jfun("theta_m", w, list(range(NZ)))
    assert jf(x0) == 0.0

    class ZeroJRun:
        door = "tangent"
        precision = "f64"
        check_precision = "f32"
        column = None

        def check_base(self, jf, j0, xN, **kw):
            self.f64_parity = {"within": True} if getattr(self, "check_precision", "f32") == "f64" else None
            return j0, xN

        def nudged(self, d, h, branch_record=None):
            dth = np.full(nc, 1.0 * h, dtype=np.float64)
            if h > 0:
                dth[[0, 1]] += 10.0
            if branch_record is not None:
                ktop = np.full(nc, 16, dtype=np.int32)
                if h > 0:
                    ktop[[0, 1]] = 22
                branch_record.set_array(1, "samfdeepcnv", "ktop", ktop)
            out = {k: v.copy() for k, v in x0.items()}
            out["rho_theta"] = dth[None, :] * rho
            return out

    rz = ZeroJRun()
    seed = g.metric_seed(x0, "theta_m", w, list(range(NZ)))
    ctx = {"w": w, "metric": "theta_m", "levels": list(range(NZ)), "column": None, "jf": jf,
           "state_at": lambda h, branch_record=None: rz.nudged({}, h, branch_record=branch_record),
           "smooth_deriv": lambda s_sm: float(np.sum(s_sm["rho_theta"]))}
    tay_z = g.ladder(rz, _bj_args(), lambda h: jf(rz.nudged({}, h)), 0.0, 1.0, seed, x0, 0.02, 1.0, branch_ctx=ctx)
    assert tay_z["branch_record"]["measure_value_share"] is None
    V.print_side_by_side("tangent", tay_z)
    assert "measure J share=n/a" in capsys.readouterr().out

def test_v4_tempo_missing_coverage_and_tile_zero_padding_invariance():
    """Audit v3 P1 #2: (a) supplying 5/10 TEMPO columns marks cols 5..9 unrecorded (5/10 changed, never 0/10);
    (b) an extra integer event in col 7 enlarging tile zero-padding marks ONLY 1/100 changed, never 100/100."""
    from woof.hex.ad import gfs_v17_branches as BR

    # (a) 5 of 10 columns supplied on both +h and -h -> cols 5..9 unrecorded -> 5/10 changed
    rp, rm = BR.BranchRecord(10), BR.BranchRecord(10)
    br5 = np.array([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]], dtype=np.int32)
    il5 = np.array([[1, 1, 1, 1, 1]], dtype=np.int32)
    rp.record_tempo_step(0, {"logs": [[{"br": br5, "il": il5}]]}, ncol=10, tile=5)
    rm.record_tempo_step(0, {"logs": [[{"br": br5, "il": il5}]]}, ncol=10, tile=5)
    d_miss = BR.diff_records(rp, rm, np.arange(10, dtype=np.int64))
    assert d_miss["changed_count"] == 5 and d_miss["changed_cells"] == [5, 6, 7, 8, 9]

    # (b) 100-col tile: -h has height 4, +h has col 7 gain an extra event enlarging height to 8 (zero-padded)
    # Test BOTH (n_events, n_tile) and (n_tile, n_events) layouts!
    for transpose in (False, True):
        nc = 100
        br_m = np.zeros((4, nc), dtype=np.int32)
        br_m[0, :] = np.arange(1, nc + 1, dtype=np.int32)
        br_m[1, :] = 42
        br_p = np.zeros((8, nc), dtype=np.int32)
        br_p[:4, :] = br_m
        br_p[5, 7] = 99   # extra event ONLY in column 7
        il_m = np.ones((2, nc), dtype=np.int32)
        il_p = np.zeros((6, nc), dtype=np.int32)
        il_p[:2, :] = il_m
        if transpose:
            br_m, br_p, il_m, il_p = br_m.T, br_p.T, il_m.T, il_p.T
        r_plus, r_minus = BR.BranchRecord(nc), BR.BranchRecord(nc)
        ax = 0 if transpose else -1
        n_br_m = np.full(nc, 2, dtype=np.int32)
        n_br_p = n_br_m.copy()
        n_br_p[7] = 6
        n_il = np.full(nc, 2, dtype=np.int32)
        r_plus.record_tempo_step(0, {"logs": [[{"br": br_p, "il": il_p, "n_br": n_br_p, "n_il": n_il}]]}, ncol=nc, tile=nc, col_axis=ax)
        r_minus.record_tempo_step(0, {"logs": [[{"br": br_m, "il": il_m, "n_br": n_br_m, "n_il": n_il}]]}, ncol=nc, tile=nc, col_axis=ax)
        d_pad = BR.diff_records(r_plus, r_minus, np.arange(nc, dtype=np.int64))
        assert d_pad["changed_count"] == 1 and d_pad["changed_cells"] == [7], (transpose, d_pad["changed_count"])

def test_v4_zero_signal_override_preserves_fail_on_nonzero_realised_slope():
    """Audit v3 P1 #3: nominal deriv_smooth=0 with f32-rounded realized slope=-1 and zero measured change
    MUST stay FAIL/3 (never overridden to NOT JUDGEABLE/4)."""
    from woof.hex.ad import gfs_v17_verdict as V

    sizes = [10.0 ** (-0.5 * i) for i in range(9)]
    floor_sm = 3.0e-6
    sm_doc = V.centred_ladder(
        lambda h: 300.0, 300.0, 0.0, sizes, floor_sm, 0.02,
        realised=lambda h: -1.0 * h,
    )
    assert sm_doc["verdict"] == V.FAIL
    full_doc = V.centred_ladder(lambda h: 300.0 + 1.0 * h + (10.0 if h > 0 else -10.0), 300.0, 1.0, sizes, floor_sm, 0.02)
    summary = {"total_columns": 100, "smooth_count": 98, "changed_count": 2, "changed_fraction": 0.02,
               "changed_cells": [0, 1], "by_scheme": {}, "by_size": [{"h": h, "changed_count": 2} for h in sizes]}
    out = V.branch_judged_ladder(
        full_doc, sm_doc, summary,
        measure_weight_share=0.02, deriv_full=1.0, deriv_smooth=0.0, floor_smooth=floor_sm, bar=0.02,
    )
    assert out["verdict"] == V.FAIL and V.exit_code(out["verdict"]) == 3

def test_v5_tempo_native_10x5_missing_coverage_and_zero_valued_event_with_counts():
    """Audit v4 P1 #2: (a) native (10 events, 5 cols) with tile=10 must mark only 5 cols recorded (5/10 changed);
    (b) an appended real zero-valued integer event with per-column counts distinguishes [5,0] from [5] (1/100 changed)
    while staying invariant to tile zero-padding height growth."""
    from woof.hex.ad import gfs_v17_branches as BR

    # (a) Native (10 events, 5 cols) with ncol=10, tile=10 -> cols 5..9 unrecorded -> 5/10 changed (never 0/10!)
    rp, rm = BR.BranchRecord(10), BR.BranchRecord(10)
    br_10x5 = np.ones((10, 5), dtype=np.uint32)
    il_10x5 = np.ones((10, 5), dtype=np.int32)
    rp.record_tempo_step(0, {"logs": [[{"br": br_10x5, "il": il_10x5}]]}, ncol=10, tile=10)
    rm.record_tempo_step(0, {"logs": [[{"br": br_10x5, "il": il_10x5}]]}, ncol=10, tile=10)
    d_miss = BR.diff_records(rp, rm, np.arange(10, dtype=np.int64))
    assert d_miss["changed_count"] == 5 and d_miss["changed_cells"] == [5, 6, 7, 8, 9]

    # (b) Real appended zero-valued integer event in col 7 (count 2 -> 3) AND tile height grows 4 -> 8:
    # ONLY col 7 changes (1/100), never 0/100 and never 100/100!
    nc = 100
    il_m = np.zeros((4, nc), dtype=np.int32)
    il_m[0, :] = 5
    il_m[1, :] = 9
    cnt_m = np.zeros((nc, 6), dtype=np.int32)
    cnt_m[:, 1] = 16
    cnt_m[:, 2] = 2

    il_p = np.zeros((8, nc), dtype=np.int32)
    il_p[:4, :] = il_m
    il_p[2, 7] = 0   # appended zero-valued integer event at col 7!
    cnt_p = cnt_m.copy()
    cnt_p[7, 2] = 3

    br_m = np.zeros((2, nc), dtype=np.uint32)
    br_p = np.zeros((4, nc), dtype=np.uint32)
    r_plus, r_minus = BR.BranchRecord(nc), BR.BranchRecord(nc)
    r_plus.record_tempo_step(0, {"logs": [[{"br": br_p, "il": il_p, "counts": cnt_p}]]}, ncol=nc, tile=nc)
    r_minus.record_tempo_step(0, {"logs": [[{"br": br_m, "il": il_m, "counts": cnt_m}]]}, ncol=nc, tile=nc)
    d_zero_ev = BR.diff_records(r_plus, r_minus, np.arange(nc, dtype=np.int64))
    assert d_zero_ev["changed_count"] == 1 and d_zero_ev["changed_cells"] == [7]

def test_v5_zero_signal_override_rejects_opposite_sign_1p8x_floor_residual():
    """Audit v4 P1 #3: nominal deriv=0, measured +0.9*floor vs realized -0.9*floor (combined residual 1.8*floor)
    MUST stay FAIL/3, never overridden to NOT JUDGEABLE/4."""
    from woof.hex.ad import gfs_v17_verdict as V

    sizes = [10.0 ** (-0.5 * i) for i in range(9)]
    fl = 1.0e-6
    sm_doc = V.centred_ladder(
        lambda h: 300.0 + (0.9 * fl if h > 0 else -0.9 * fl),
        300.0, 0.0, sizes, fl, 0.02,
        realised=lambda h: (-0.9 * fl if h > 0 else 0.9 * fl),
    )
    assert sm_doc["verdict"] == V.FAIL
    assert not V._is_zero_smooth_signal(sm_doc["rows"], 0.0, fl)
    full_doc = V.centred_ladder(lambda h: 300.0 + h + (10.0 if h > 0 else -10.0), 300.0, 1.0, sizes, fl, 0.02)
    summary = {"total_columns": 100, "smooth_count": 98, "changed_count": 2, "changed_fraction": 0.02,
               "changed_cells": [0, 1], "by_scheme": {}, "by_size": [{"h": h, "changed_count": 2} for h in sizes]}
    out = V.branch_judged_ladder(
        full_doc, sm_doc, summary,
        measure_weight_share=0.02, deriv_full=1.0, deriv_smooth=0.0, floor_smooth=fl, bar=0.02,
    )
    assert out["verdict"] == V.FAIL and V.exit_code(out["verdict"]) == 3

def test_v5_real_tempo_phase2_f64_forward_log_branches(monkeypatch):
    """Audit v4 P1 #5: exercise the REAL TempoPhase2F64.forward(..., log_branches=True) signature & return dict
    directly into BranchRecord.record_tempo_step (CPU-only via numpy array shim)."""
    import types
    from woof.hex.ad import f64_comparison as F64
    from woof.hex.ad import gfs_v17_branches as BR
    from woof.ad.tempo_gfs import phase2 as P2, runtime as R

    # Pure-NumPy CPU shim for _cp() inside TempoPhase2F64.forward
    monkeypatch.setattr(F64, "_cp", lambda: np)
    nz, nc = 4, 10

    record_calls = []
    class FakeTwin:
        def record(self, fields, ctx, cols, **kw):
            record_calls.append(dict(kw))
            n = len(cols)
            nout = len(R.OUT_FIELDS) * nz + len(R.OUT_SURFACE)
            yout = np.zeros((nout, n), dtype=np.float64)
            # Echo t back so th stays finite
            yout[:nz, :] = fields["t"][:, cols]
            out = {"yout": yout}
            if kw.get("log_branches"):
                br = np.zeros((2, n), dtype=np.uint32)
                il = np.zeros((4, n), dtype=np.int32)
                cnt = np.zeros((n, 6), dtype=np.int32)
                cnt[:, 1] = 8
                cnt[:, 2] = 2
                il[0, :] = 1
                if len(record_calls) > 1:
                    il[1, 3] = 0
                    cnt[3, 2] = 3   # col 3 gets an extra zero-valued event on second call
                out.update({"br": br, "il": il, "bcap": 8, "icap": 3, "counts": cnt})
            return out

    fake_p2_f32 = types.SimpleNamespace(
        nz=nz, dt=600.0, n_sub=1, sub_dt=600.0, mp_tend_lim=1.0, tile=10,
        rt=None, tw=FakeTwin(), cfg=None, ctx=None,
    )
    tp2 = F64.TempoPhase2F64(fake_p2_f32)
    th = np.full((nz, nc), 300.0, dtype=np.float64)
    pres = np.full((nz, nc), 1.0e5, dtype=np.float64)
    zi = np.linspace(0.0, 4000.0, nz + 1)[:, None] * np.ones((1, nc))
    wi = np.zeros((nz + 1, nc), dtype=np.float64)
    sp = {k: np.zeros((nz, nc), dtype=np.float64) for k in P2.SPECIES}

    # (a) Default log_branches=False: untouched fast path
    rec_off = tp2.forward(th, pres, zi, wi, sp)
    assert rec_off["logs"] is None and record_calls[-1].get("keep") is False

    # (b) log_branches=True: no TypeError, returns logs + inside + counts, feeds straight into BranchRecord
    record_calls.clear()
    rec1 = tp2.forward(th, pres, zi, wi, sp, log_branches=True)
    rec2 = tp2.forward(th, pres, zi, wi, sp, log_branches=True)
    assert rec1["logs"] is not None and rec1["inside"] is not None
    assert record_calls[0].get("log_branches") is True and record_calls[0].get("prune") is False
    b1, b2 = BR.BranchRecord(nc), BR.BranchRecord(nc)
    b1.record_tempo_step(0, rec1, nc, tp2.tile)
    b2.record_tempo_step(0, rec2, nc, tp2.tile)
    d = BR.diff_records(b1, b2, np.arange(nc, dtype=np.int64))
    assert d["changed_count"] == 1 and d["changed_cells"] == [3]

def test_v5_gap_share_0over0_none_and_1e308_pct_overflow_na(capsys):
    """Audit v4 P2 #2: computed 0/0 gap share is None (prints n/a, never +0.0%), and 1e308*100 overflow prints n/a."""
    from woof.hex.ad import gfs_v17_verdict as V

    # (a) 0/0 gap share -> None -> "gap_share=n/a"
    rows = [{"h": 0.1, "dJ_plus": 0.1, "dJ_minus": -0.1, "centred": 1.0, "ratio": 1.0}]
    gap = V._gap_analysis(rows, rows, 1.0, 1.0, 1e-6)
    assert gap[0]["set_aside_gap_share"] is None

    # (b) Finite 1e308 overflowing on *100.0 -> prints "n/a", NEVER "+inf%"
    doc = {
        "verdict": V.NOT_JUDGEABLE,
        "full_mesh": {"rows": [{"h": 0.1, "ratio": 1.0}, {"h": 0.03, "ratio": 1.0}]},
        "smooth_columns": {"rows": [{"h": 0.1, "ratio": 1.0}, {"h": 0.03, "ratio": 1.0}]},
        "branch_record": {
            "total_columns": 100, "smooth_columns": 98, "set_aside_count": 2,
            "set_aside_fraction": 0.02, "measure_weight_share": 0.02,
            "measure_value_share": 1.0e308, "measure_derivative_share": 1.0e308,
            "gap_by_size": [
                {"h": 0.1, "set_aside_gap_share": gap[0]["set_aside_gap_share"], "unexplained_over_floor": 0.0},
                {"h": 0.03, "set_aside_gap_share": 1.0e308, "unexplained_over_floor": 0.0},
            ],
            "by_size": [{"h": 0.1, "changed_count": 2}, {"h": 0.03, "changed_count": 2}],
            "by_scheme": {},
        },
    }
    V.print_side_by_side("tangent", doc)
    out = capsys.readouterr().out
    assert out.count("gap_share=n/a") == 2
    assert "measure J share=n/a" in out and "deriv share=n/a" in out
    assert "+inf%" not in out and "+0.0%" not in out

def test_v6_tempo_short_first_tile_keeps_col_ids_and_no_counts_zero_event_not_missed():
    """Audit v5 P1 #2: (a) short first tile (49 of 50 cols) marks column 49 missing (never shifts tile 1 to mark 99!);
    (b) without per-column counts, an appended zero-valued event row is NEVER reported as 0/100 changed."""
    from woof.hex.ad import gfs_v17_branches as BR

    # (a) ncol=100, tile=50: tile 0 has 49 cols (col 49 absent), tile 1 has 50 cols (cols 50..99)
    nc = 100
    t0_49 = np.ones((2, 49), dtype=np.int32)
    t1_50 = np.ones((2, 50), dtype=np.int32)
    rp, rm = BR.BranchRecord(nc), BR.BranchRecord(nc)
    rp.record_tempo_step(0, {"logs": [[{"br": t0_49, "il": t0_49}, {"br": t1_50, "il": t1_50}]]}, ncol=nc, tile=50)
    rm.record_tempo_step(0, {"logs": [[{"br": t0_49, "il": t0_49}, {"br": t1_50, "il": t1_50}]]}, ncol=nc, tile=50)
    d_short = BR.diff_records(rp, rm, np.arange(nc, dtype=np.int64))
    assert d_short["changed_cells"] == [49], d_short["changed_cells"]

    # (b) Without counts, appending a zero-valued row (height 2 -> 3) is conservatively flagged (never 0/100!)
    il_m = np.ones((2, nc), dtype=np.int32)
    il_p = np.zeros((3, nc), dtype=np.int32)
    il_p[:2, :] = il_m
    br_same = np.ones((2, nc), dtype=np.uint32)
    rp2, rm2 = BR.BranchRecord(nc), BR.BranchRecord(nc)
    rp2.record_tempo_step(0, {"logs": [[{"br": br_same, "il": il_p}]]}, ncol=nc, tile=nc)
    rm2.record_tempo_step(0, {"logs": [[{"br": br_same, "il": il_m}]]}, ncol=nc, tile=nc)
    d_zero_nc = BR.diff_records(rp2, rm2, np.arange(nc, dtype=np.int64))
    assert d_zero_nc["changed_count"] == nc

def test_v6_zero_signal_override_preserves_fail_on_negative_step_1p8x_floor_residual():
    """Audit v5 P1 #3: negative-step residual of 1.8*floor (dp=0, rp=0, dm=-0.9*fl, rm=+0.9*fl)
    MUST stay FAIL/3, never overridden to NOT JUDGEABLE/4."""
    from woof.hex.ad import gfs_v17_verdict as V

    sizes = [10.0 ** (-0.5 * i) for i in range(9)]
    fl = 1.0e-6
    sm_doc = V.centred_ladder(
        lambda h: 300.0 + (0.0 if h > 0 else -0.9 * fl),
        300.0, 0.0, sizes, fl, 0.02,
        realised=lambda h: (0.0 if h > 0 else 0.9 * fl),
    )
    assert sm_doc["verdict"] == V.FAIL
    assert not V._is_zero_smooth_signal(sm_doc["rows"], 0.0, fl)
    full_doc = V.centred_ladder(lambda h: 300.0 + h + (10.0 if h > 0 else -10.0), 300.0, 1.0, sizes, fl, 0.02)
    summary = {"total_columns": 100, "smooth_count": 98, "changed_count": 2, "changed_fraction": 0.02,
               "changed_cells": [0, 1], "by_scheme": {}, "by_size": [{"h": h, "changed_count": 2} for h in sizes]}
    out = V.branch_judged_ladder(
        full_doc, sm_doc, summary,
        measure_weight_share=0.02, deriv_full=1.0, deriv_smooth=0.0, floor_smooth=fl, bar=0.02,
    )
    assert out["verdict"] == V.FAIL and V.exit_code(out["verdict"]) == 3


def test_param_grad_common_recheck_fails_a_multiplier_that_agreed_only_on_its_own_columns(monkeypatch):
    """--branch-judge: vapour sets aside column 0 and agrees on the other 99 (its error on columns 2..99 cancels
    against column 1), theta sets aside column 1 and agrees on its 99; moved together they set aside both. The sets
    differ; on the 98 common columns vapour reads 98/101 = 0.9703, and the door never offers AGREES ON 98 OF
    100 COLUMNS."""
    import types
    nc = 100
    w = np.ones(nc, dtype=np.float64)
    rho = np.ones((NZ, nc), dtype=np.float64)
    x0 = {"rho": rho, "rho_theta": 300.0 * rho, "rho_u": np.zeros((NZ, nc)),
          "rho_w": np.zeros((NZ + 1, nc)), "scalars": np.zeros((1, NZ, nc))}
    true_qv = np.ones(nc)
    true_qv[1] = 4.0
    adj_qv = np.full(nc, 101.0 / 98.0)
    adj_qv[:2] = 1.0
    true_th = np.full(nc, 20.0)
    adj_th = np.full(nc, 20.0)

    class R:
        door, dt, steps, precision, check_precision, column = "param-grad", 600.0, 2, "f32", "f32", None

        def __init__(self):
            self.x0, self.receipts = x0, []
            self.window = types.SimpleNamespace(ext_tables=[{f: 1.0 for f in g.PARAMS}],
                                                physics_op=types.SimpleNamespace(ad_step=lambda k, a, p, dt: None))

        def forward(self):
            return x0

        def check_base(self, jf, j0, xN, **kw):
            self.f64_parity = {"within": True} if getattr(self, "check_precision", "f32") == "f64" else None
            return j0, xN

        def adjoint(self, seed_in):
            col_s = np.sum(seed_in["rho_theta"], axis=0)
            atend = {f"d{f}": 0.0 for f in g.PARAMS}
            atend["dtheta"] = float(np.sum(col_s * adj_th))
            atend["dqv"] = float(np.sum(col_s * adj_qv))
            return self.window.physics_op.ad_step(0, atend, None, self.dt)

        def receipt(self, extra):
            self.receipts.append(json.loads(json.dumps(extra, allow_nan=False)))

    def forward_scaled(r, alpha, only=None, branch_record=None):
        names = list(g.PARAMS) if only is None else ([only] if isinstance(only, str) else list(only))
        dh = float(alpha) - 1.0
        dth = np.zeros(nc)
        ktop = np.full(nc, 16, dtype=np.int32)
        for name, true, flip in (("qv", true_qv, 0), ("theta", true_th, 1)):
            if name in names:
                dth += true * dh
                if dh > 0:
                    dth[flip] += 20.0
                    ktop[flip] = 25
        if branch_record is not None:
            branch_record.set_array(1, "samfdeepcnv", "ktop", ktop)
        out = {k: v.copy() for k, v in x0.items()}
        out["rho_theta"] = (300.0 + dth[None, :]) * rho
        return out

    monkeypatch.setattr(g, "region_weights", lambda run, args, door: (w, "toy 100", list(range(NZ))))
    monkeypatch.setattr(g, "tendency_dot", lambda a, b: a * b)
    monkeypatch.setattr(g, "_forward_scaled", forward_scaled)
    r = R()
    code = g._param_grad(r, _bj_args())
    doc = r.receipts[-1]
    chk = doc["check"]
    assert chk["alone"]["qv"]["verdict"].startswith(g.V.AGREES_SMOOTH_PREFIX)
    assert chk["alone"]["theta"]["verdict"].startswith(g.V.AGREES_SMOOTH_PREFIX)
    # the 3 per cent shows on the common columns: in the together ladder there (NOT JUDGEABLE) or in vapour's own
    # re-check (FAIL); either way nothing is offered on 98 of 100 columns and vapour's value is not offered
    assert code in (3, 4) and chk["verdict"] in (g.V.FAIL, g.V.NOT_JUDGEABLE) and chk["offered"] is False
    assert not chk["verdict"].startswith(g.V.AGREES_SMOOTH_PREFIX)
    assert chk["branch_union"]["set_aside_cells"] == [0, 1]
    if "common_smooth_recheck" in chk:
        assert chk["common_smooth_recheck"]["alone"]["qv"]["verdict"] == g.V.FAIL
    assert doc["params"].get("smooth_only_gradient", {}).get("qv") is None or chk["verdict"] == g.V.NOT_JUDGEABLE
    # without the word the door is 0.7.1's: no branch record is asked for and no union is read
    asked = []
    monkeypatch.setattr(g, "_forward_scaled", lambda r_, a, only=None, branch_record=None:
                        (asked.append(branch_record), forward_scaled(r_, a, only))[1])
    r0 = R()
    g._param_grad(r0, _args())
    assert asked and all(b is None for b in asked)
    assert "branch_union" not in r0.receipts[-1]["check"] and "common_smooth_recheck" not in r0.receipts[-1]["check"]


def _made_ladder(model, floor=1e-9):
    from woof.hex.ad import gfs_v17_verdict as V
    return V.centred_ladder(model, 0.0, 1.0, [10.0 ** (-k / 2.0) for k in range(10)], floor, 0.01)


@pytest.mark.parametrize("bend", [0.0, 0.05])
def test_the_full_ladder_does_not_offer_a_gradient_the_model_follows_one_way_only(bend):
    """THE BREAKAGE THIS PREVENTS (20 Dec 2026): a model that answers 1.6 of the prediction upward and 0.4 downward has the centred ratio
    1.000 at every size, and the full check offered its gradient as AGREES TO FIRST ORDER with a share of 100 %."""
    from woof.hex.ad import gfs_v17_verdict as V
    doc = _made_ladder(lambda h: h + 0.6 * abs(h) + bend * h * h)
    assert doc["verdict"] == V.NOT_JUDGEABLE and "one gets 1.600 of the prediction and the other 0.400" in doc["reason"]
    far = V.reach(doc["rows"])
    assert far["share"] == pytest.approx(1.0) and not far["places_edits"] and not V.holds(far)
    assert "the change up and the change down differ" in far["words"]


@pytest.mark.parametrize("model, floor, verdict", [
    (lambda h: h + 0.3 * h * h, 1e-9, "PASS"),                              # bends at 1 K, even at the small sizes
    (lambda h: 1.006 * h + 0.2 * h * h, 1e-9, "AGREES TO FIRST ORDER"),     # a steady 0.6 % off, and bends
    (lambda h: h + 2e-5 * (1 if int(abs(h) * 1e7) % 2 else -1), 2e-5, "AGREES TO FIRST ORDER"),      # the small sizes are all rounding
])
def test_a_forward_that_only_bends_or_rounds_keeps_its_verdict(model, floor, verdict):
    from woof.hex.ad import gfs_v17_verdict as V
    doc = _made_ladder(model, floor)
    assert doc["verdict"] == verdict and all(r["asymmetry"] is not None for r in doc["rows"]) and V.reach(doc["rows"])["places_edits"]

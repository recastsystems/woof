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


def test_a_forward_that_is_not_smooth_is_not_judgeable_and_not_offered(toy_door, capsys, tmp_path):
    """The 120 km sensitivity's case: the forward difference itself is not steady over the sizes. The old check
    printed FAIL for it; the house test says it cannot judge, and the door offers nothing."""
    r = toy_door("sensitivity", switch=1.0)
    code = g._sensitivity(r, _args())
    out = capsys.readouterr().out
    assert code == 4 and "gfs_v17 check NOT JUDGEABLE" in out and "not offered" in out
    assert "gfs_v17 check PASS" not in out and "gfs_v17 check FAIL" not in out
    assert not (tmp_path / "sensitivity.nc").exists() and (tmp_path / "sensitivity.NOT-JUDGEABLE.nc").is_file()
    check = r.receipts[-1]["check"]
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
    assert V.EXIT == {"PASS": 0, "AGREES TO FIRST ORDER": 0, "FAIL": 3, "NOT JUDGEABLE": 4}
    assert V.OFFERED == ("PASS", "AGREES TO FIRST ORDER")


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
    assert V.multiplier_verdict(_rows(-4e-2, [1.0004, 0.9951, 0.9790]), bar)["verdict"] == V.AGREES      # two sizes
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
        if "qv" in names:          # a jump of one absolute size, whatever the step: not a derivative
            j += 2.0e-5 * (1.0 if alpha > 1.0 else -1.0)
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
    # the together ladder moves the offered multipliers only: theta (every other one is not checked alone)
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
    assert "not the window's model" in check["taylor"]["reason"]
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

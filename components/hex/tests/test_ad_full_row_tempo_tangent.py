# SPDX-License-Identifier: Apache-2.0
"""The global rows whose TEMPO adjoint is the block reverse run the double-precision TEMPO tangent (ti2.tlf.cubin).

What it prevents: the 120 km full-physics row (hrrrv5-full-x1.40962) ran the float32 dual-number tangent
(tlfd-fp32.cubin) against the block reverse, whose partials are double. The tangent then forms the cloud scheme's
partial derivatives from float32 intermediates and the reverse does not, so the two sides differ by a fixed rounding of
each coefficient. That difference does not change sign with the test direction: on the self-form dot its readings lean
one way, and the release check read 6 of 8 directions positive, mean +0.04 roundings at standard error 0.01, a drift
FAIL, in 0.6.2 and in the 0.7.0 candidate alike (26 Nov 2026). The default 120 km row runs ti2.tlf.cubin for the same
reason (40a9d2f3b, 13 Nov 2026) and reads mean -0.00, standard error 0.02 on the same 8 directions.

The limited-area rows and classes keep the float32 tangent: their documented readings were measured on it, and on
their documented windows the readings scatter far more than such a lean (12 km, 15 steps: standard error 0.34; 3 km:
-1.20 to +1.31). No card."""
import math

import numpy as np

from woof.hex import ad_doors as d
from woof.hex import dot_bar

DOUBLE = "latest/img/ti2.tlf.cubin"
FULL = ("hrrrv5-any-full", "hrrrv5-full-x1.40962")


def _global(row: dict) -> bool:
    kind = ((row.get("made_from") or {}).get("window_class") or {}).get("mesh_kind")
    return row.get("mesh") is None or kind == "global"


def test_every_global_row_with_the_block_reverse_runs_the_double_tangent():
    table = d.load_table()
    checked = []
    for name, row in table["rows"].items():
        assets = row.get("assets") or {}
        if not _global(row) or not assets.get("tempo_block_cubin"):
            continue
        assert assets.get("tempo_tlf_cubin") == DOUBLE, (name, assets.get("tempo_tlf_cubin"))
        checked.append(name)
    assert set(FULL) | {"hrrrv5-any", "hrrrv5-x1.40962"} <= set(checked), checked


def test_no_global_window_class_swaps_the_float32_tangent_back_in():
    table = d.load_table()
    for sname, suite in table["suites"].items():
        for cls in suite.get("window_classes") or []:
            tlf = (cls.get("assets") or {}).get("tempo_tlf_cubin")
            if cls.get("mesh_kind") == "limited-area" or tlf is None:
                continue
            assert tlf == DOUBLE, (sname, cls.get("from_recipe"), tlf)


def test_the_full_rows_say_which_tangent_they_run_and_why():
    table = d.load_table()
    for name in FULL:
        what = table["rows"][name]["what"]
        assert "TEMPO tangent runs in double precision (ti2.tlf.cubin" in what, name
        assert "6 of 8 positive, mean +0.04 roundings, standard error 0.01" in what, name
        assert "TEMPO tangent runs in float32" not in what, name


# ------------------------------------------------------------------ the mechanism, on the processor
def _readings(tangent: str, n=20_000, k=40, half=25, seeds=range(1, 9)):
    """Self-form dot readings (woof.hex.dot_bar.roundings) of an operator that is exact in real arithmetic: a chain of k
    elementwise nonlinear operations (exp, rational, sqrt) on a float32 trajectory, then a symmetric smoothing. The
    reverse sweeps double partials evaluated from the float32 primal (as the TEMPO block reverse does); the tangent
    either forms float32 partials from float32 intermediates (a float32 dual number) or sweeps the same double partials."""
    f32 = np.float32
    a = np.random.default_rng(7).uniform(0.2, 2.0, n).astype(f32)
    ops = [i % 3 for i in range(k)]
    prim = [a]
    for op in ops:
        a = (np.exp(-a) + f32(0.5)) if op == 0 else ((a / (f32(1) + a)) * f32(3)) if op == 1 else (np.sqrt(a) + f32(0.1))
        prim.append(a.astype(f32))
    j64, j32 = [], []
    for i, op in enumerate(ops):
        x = prim[i].astype(np.float64)
        j64.append(-np.exp(-x) if op == 0 else 3.0 / (1.0 + x) ** 2 if op == 1 else 0.5 / np.sqrt(x))
        j32.append((-(prim[i + 1] - f32(0.5))).astype(f32) if op == 0
                   else (f32(3) / ((f32(1) + prim[i]) * (f32(1) + prim[i])).astype(f32)).astype(f32) if op == 1
                   else (f32(0.5) / (prim[i + 1] - f32(0.1))).astype(f32))
    ker = np.ones(2 * half + 1) / (2 * half + 1)

    def smooth(v):
        return np.convolve(np.pad(v, half, mode="wrap"), ker, mode="valid")

    out = []
    for s in seeds:
        x = np.random.default_rng(1000 + s).standard_normal(n).astype(f32)
        if tangent == "float32":
            t = x
            for jk in j32:
                t = (jk * t).astype(f32)
            y = smooth(t.astype(np.float64)).astype(f32)
        else:
            t = x.astype(np.float64)
            for jk in j64:
                t = jk * t
            y = smooth(t).astype(f32)
        y64 = y.astype(np.float64)
        w = (y64 / float(np.sum(y64 * y64))).astype(f32)
        g = smooth(w.astype(np.float64))
        for jk in reversed(j64):
            g = jk * g
        y_mx = float(np.sum(w.astype(np.float64) * y64))
        x_mty = float(np.sum(x.astype(np.float64) * g.astype(f32).astype(np.float64)))
        out.append(dot_bar.roundings(y_mx, x_mty))
    return out


def test_a_float32_tangent_against_a_double_reverse_leans_one_way_and_the_drift_bar_catches_it():
    bar = dot_bar.bar_of(d.load_table(), "roundings")
    lean = dot_bar.judge_many(_readings("float32"), bar)
    assert lean["no_drift"] is False and lean["pass"] is False, lean
    assert lean["positive"] in (0, 8) and abs(lean["mean"]) > 10 * lean["se"], lean


def test_the_double_tangent_against_the_same_reverse_does_not_lean():
    bar = dot_bar.bar_of(d.load_table(), "roundings")
    flat = dot_bar.judge_many(_readings("double"), bar)
    assert flat["pass"] is True and flat["no_drift"] is True, flat
    assert all(abs(r) < 0.05 for r in flat["readings"]), flat
    assert math.isfinite(flat["mean"])


# ------------------------------------------------------------------ offered since the double tangent read no drift on a card
def test_the_full_rows_are_offered_since_their_double_tangent_read_no_drift_on_a_card():
    """What it prevents: the full rows kept refused after their fix was read on a card. On a 96 GB card (30 Nov 2026,
    the 0.7.0 candidate wheel) adjoint-test --row hrrrv5-full-x1.40962 --steps 1 --dot-directions 8 with the double
    tangent read 4 of 8 directions positive, mean -0.00 roundings, standard error 0.01 (door PASS), and the float32
    control on the same card 6 of 8, +0.04, FAIL (hrrrv5-drift arms A and R)."""
    table = d.load_table()
    assert d.FULL_ROWS_REFUSED is None
    assert table["rows"]["hrrrv5-full-x1.40962"]["assets"]["tempo_tlf_cubin"] == DOUBLE
    d.refuse_full_rows("hrrrv5-full-x1.40962", table["rows"]["hrrrv5-full-x1.40962"], "adjoint-test")
    d.refuse_full_rows("hrrrv5-full-x1.163842", {"generated": {"suite": "hrrrv5-full", "from_row": "hrrrv5-any-full"}},
                       "sensitivity")


def test_every_door_takes_the_full_row_past_the_table_refusals_to_the_card_check(tmp_path, monkeypatch):
    import argparse
    import pytest
    monkeypatch.setattr(d, "refuse_no_local_gpu", lambda: (_ for _ in ()).throw(AssertionError("reached the card")))
    for door in ("tangent", "adjoint-test", "sensitivity", "param-grad"):
        args = argparse.Namespace(row="hrrrv5-full-x1.40962", mesh=None, out=str(tmp_path / door), steps=None)
        with pytest.raises(AssertionError, match="reached the card"):
            d.Context(args, door)


def test_a_reason_set_again_refuses_the_full_rows_by_name_and_not_the_default_rows(monkeypatch):
    """The switch stays: a full row that fails the drift bar again is refused by name before any card or asset."""
    import pytest
    monkeypatch.setattr(d, "FULL_ROWS_REFUSED", "the full-physics rows fail the dot test's drift bar")
    table = d.load_table()
    with pytest.raises(d.AdDoorError, match=r"adjoint-test: row hrrrv5-full-x1.40962: .*drift bar. Nothing ran"):
        d.refuse_full_rows("hrrrv5-full-x1.40962", table["rows"]["hrrrv5-full-x1.40962"], "adjoint-test")
    for name in ("hrrrv5-x1.40962", "hrrrv5-q12.96.2890.n40.60w91.30", "hrrrv5-q3.96.38278.n40.60w91.30"):
        d.refuse_full_rows(name, table["rows"][name], "adjoint-test")

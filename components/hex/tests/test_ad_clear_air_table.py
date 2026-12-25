# SPDX-License-Identifier: Apache-2.0
"""The amounts TEMPO's derivative in clear air is read at are woof's own, in both of hex's readings.

THE BREAKAGE: read in one pass with 1e-6 kg/kg of all five condensates in place, rain below 0 C froze onto ice, snow and
graupel that are not there: the derivative said +0.31 to +0.33 K for each g/kg of rain where the forecast cools by 0.05 to
0.08, and at a trace of rain it was up to a hundred times the forecast's change.  woof reads cloud water and rain in one pass
and the frozen three in another (woof.ad.tempo_gfs.clear_air); the window runner is Rust and holds the table a second time."""
from __future__ import annotations

import re
import types
from pathlib import Path

import numpy as np
import pytest

CA = pytest.importorskip("woof.ad.tempo_gfs.clear_air")
from woof.hex.ad.compiled import tempo_fast  # noqa: E402

RUNNER = Path(__file__).resolve().parents[1] / "rust/hexad/src/runner/tempo_adw.rs"


def test_the_runner_s_table_is_gpuwm_s():
    if not RUNNER.is_file():
        pytest.skip("the runner's source is not in this install")
    line = next(q for q in RUNNER.read_text(encoding="utf-8").splitlines() if q.startswith("const SWEEPS:")).split(" = ")[1]
    groups = [[(int(j), float(t)) for j, t in re.findall(r"\((\d+), ([\d.]+)\)", g)] for g in re.findall(r"&\[([^&]*)\]", line)]
    field = {k: 5 + j for j, k in enumerate(CA.CONDENSATE)}
    assert groups == [[(field[k], CA.TIMES[k]) for k in group] for group in CA.SWEEPS]


def test_rain_is_read_beside_no_ice_that_is_not_there(monkeypatch):
    """The zero-tape phase two on a toy call in which rain freezes onto anything frozen and evaporates where nothing is."""
    monkeypatch.setitem(__import__("sys").modules, "cupy", np)
    least, zt = CA.CLEAR_AIR_AMOUNT, types.SimpleNamespace(ctx=None)
    zt.clear_air_amount = least

    def reverse(rec, yb3, sfc0):
        x, xb = rec["x_in"], np.zeros((12, 1, 3), np.float32)
        frozen = (x[7:10] > 0).any(axis=0)
        xb[6] = np.where(frozen, 333.0, -70.0) * (x[6] > 1e-12)
        return xb
    zt.tw = types.SimpleNamespace(record_f32=lambda x, ctx: {"x_in": x}, adj_f32=reverse)
    x = np.zeros((12, 1, 3), np.float32)
    x[8, 0, 1], x[6, 0, 2] = 1e-4, 1e-9                          # the second cell has snow, the third a trace of rain
    rec = {"x_in": x}
    got = tempo_fast.ZeroTapeTempoPhase2._from_above(zt, rec, reverse(rec, None, None), None, None)
    assert got[6].tolist() == [[-70.0, 333.0, -70.0]]

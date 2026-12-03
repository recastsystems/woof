"""RRTMGP's interface temperature never divides by a zero log-pressure gap.

The breakage this prevents: on GFS v17's 127-level grid (79.3 km lid) a 60 km run stopped at step 41
(forecast hour 4) with 2,667 non-finite values over 21 cold East Antarctic columns. gfs_rad_prep clamps
every layer pressure below the gas tables' lowest (lw_pmin, 1.0051836 Pa) to that edge; when the two top
layers both clamp, cmp_tlev's (db_k1 - da_k) / (da_k1 - da_k) is 0/0 in binary32 (NaN, which passes the
temperature clamps and spreads through the longwave heating) and a signed infinity in binary64. The
interpolation now falls back to the unclamped layer and interface pressures when the clamped gap is zero,
and to the mean of the two layer temperatures when those are equal too; a nonzero gap takes the old
expression, so every column that never clamps two adjacent layers is unchanged bit for bit.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

SRC = Path(__file__).resolve().parents[1] / "woof" / "core" / "kernels" / "gfs_rrtmgp.cu"


def _tlev_block() -> str:
    text = SRC.read_text(encoding="utf-8")
    start = text.index("A(w.t_lev, k) =")
    return text[start - 400:start + 900]


def test_no_unguarded_division_by_the_clamped_log_pressure_gap() -> None:
    block = _tlev_block()
    assert not re.search(r"/\s*\(\s*da_k1\s*-\s*da_k\s*\)", block), "cmp_tlev divides by (da_k1 - da_k) unguarded"
    assert re.search(r"denom\s*!=\s*\(R\)\s*0", block), "the zero-gap guard is gone"


def test_the_fallback_reads_the_unclamped_pressures_and_has_its_own_guard() -> None:
    block = _tlev_block()
    assert "in.prsl" in block and "in.prsi" in block
    assert re.search(r"udenom\s*!=\s*\(R\)\s*0", block)
    assert "0.5" in block and "(tl + tu)" in block


_OLD_LINE = "      A(w.t_lev, k) = tl + (tu - tl) * (db_k1 - da_k) / (da_k1 - da_k);\n"


def _unguarded_source(tmp_path):
    text = SRC.read_text(encoding="utf-8")
    start = text.index("      const R denom = da_k1 - da_k;\n")
    end = text.index("      }\n", text.index("A(w.t_lev, k) = (udenom")) + len("      }\n")
    old = tmp_path / "gfs_rrtmgp_unguarded.cu"
    old.write_text(text[:start] + _OLD_LINE + text[end:], encoding="utf-8")
    return old


def _clamp_top_two_layers(o):
    """Both top layers (and the interface between them) below lw_pmin, 1.0051836 Pa, as a 79.3 km lid gives."""
    o = dict(o)
    p_lay, p_lev = o["in_p_lay"].copy(), o["in_p_lev"].copy()
    L = p_lay.shape[1]
    p_lay[:, L - 2], p_lay[:, L - 1] = 0.967, 0.580
    p_lev[:, L - 1], p_lev[:, L] = 0.75, 0.40
    p_lev[:, L - 2] = np.minimum(p_lev[:, L - 2], 0.5 * (p_lay[:, L - 3] + 0.967))
    o["in_p_lay"], o["in_p_lev"] = p_lay, p_lev
    return o


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["single", "double"])
def test_two_top_layers_under_the_table_edge_give_finite_heating(precision, monkeypatch):
    pytest.importorskip("cupy")
    import test_gfs_radiation as tr
    o = _clamp_top_two_layers(tr._oracle())
    monkeypatch.setattr(tr, "_oracle", lambda: o)
    _, g, _ = tr._run(precision)
    for key in ("htrlw", "flwu", "flwd", "t_lay"):
        assert np.isfinite(g[key]).all(), key


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["single", "double"])
def test_the_guard_changes_no_word_where_no_two_top_layers_clamp(precision, monkeypatch, tmp_path):
    pytest.importorskip("cupy")
    import test_gfs_radiation as tr
    from woof.core import gfs_radiation as gr
    _, guarded, _ = tr._run(precision)
    monkeypatch.setattr(gr, "_SRC", str(_unguarded_source(tmp_path)))
    _, unguarded, _ = tr._run(precision)
    assert guarded.keys() == unguarded.keys()
    for key in guarded:
        a, b = np.asarray(guarded[key]), np.asarray(unguarded[key])
        assert a.tobytes() == b.tobytes(), key


@pytest.mark.gpu
def test_control_the_unguarded_line_gives_non_finite_heating_there(monkeypatch, tmp_path):
    """The finite-heating test above can fail: the pre-guard line, same clamped columns, binary32."""
    pytest.importorskip("cupy")
    import test_gfs_radiation as tr
    from woof.core import gfs_radiation as gr
    o = _clamp_top_two_layers(tr._oracle())
    monkeypatch.setattr(tr, "_oracle", lambda: o)
    monkeypatch.setattr(gr, "_SRC", str(_unguarded_source(tmp_path)))
    _, g, _ = tr._run("single")
    assert not np.isfinite(g["htrlw"]).all()

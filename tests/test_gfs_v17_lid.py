"""WOOF_GFS_V17_RAD_LID_LAYERS (experimental, opt-in): radiation layers above the gfs_v17 model lid.

Off, the radiation object is the one the host always built; on, the column the radiation sees is closed above the
lid and the model's layers get their share of the result. Run on the CPU with numpy standing in for the card.
"""
from __future__ import annotations

import numpy as np
import pytest

from woof.core import gfs_v17_lid as lid

L, NC = 55, 3


class _Inner:
    """A stand-in GFS radiation object: numpy arrays, a recording run, RRTMGP's lowest table pressure."""
    cp = np
    dt = np.float64
    lw = {"press_ref_min": 1.005183574463}

    def __init__(self, nlay, **kw):
        self.nlay = nlay
        self.kw = kw
        self.seen = None
        self.chunk = 4096

    def run(self, cols, ts, cells, nmesh, aer=None, **kw):
        self.seen = (cols, aer, kw)
        n = self.nlay
        return {"htrsw": np.arange(n * NC, dtype=float).reshape(n, NC), "htrlw": np.ones((n, NC)),
                "fswd": np.zeros((n + 1, NC)), "sfcdsw": np.full(NC, 7.0), "topflw_up": np.full(NC, 240.0)}

    def dcyc2t3(self, inp, *a, **k):
        return self.nlay


def _cols():
    pi = np.geomspace(1.0e5, 1143.0, L + 1)[:, None] * np.ones((1, NC))
    pl = np.sqrt(pi[:-1] * pi[1:])
    cols = {"prsi": pi, "prsl": pl, "tgrs": np.linspace(290.0, 230.0, L)[:, None] * np.ones((1, NC)),
            "q": np.full((L, NC), 3.0e-6), "o3": np.full((L, NC), 1.6e-5),
            "effc": np.full((L, NC), 10.0), "effi": np.full((L, NC), 30.0), "effs": np.full((L, NC), 100.0)}
    for k in ("qc", "qi", "qr", "qs", "cnvw"):
        cols[k] = np.full((L, NC), 1.0e-6)
    cols["tsfc"] = np.full(NC, 300.0)
    return cols


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(lid.ENV, raising=False)


def test_off_builds_the_radiation_the_host_always_built():
    rad = lid.build(_Inner, L, numerics="fast", precision="single", data_dir="x")
    assert type(rad) is _Inner and rad.nlay == L and rad.kw == {"precision": "single", "data_dir": "x"}
    lid.refuse_in_derivative("twin")
    lid.refuse_on_fast_float("fast")


def test_on_closes_the_column_above_the_lid_and_returns_the_model_layers(monkeypatch):
    monkeypatch.setenv(lid.ENV, "4")
    rad = lid.build(_Inner, L, numerics="fast", precision="single", data_dir="x")
    assert rad.nlay == L and rad._inner.nlay == L + 4
    rad.chunk = 2048                                   # attribute writes reach the inner radiation
    assert rad._inner.chunk == 2048
    assert rad.dcyc2t3({}) == L                        # dcyc2t3 runs on the model's layers
    aer = {"sw_tau": np.ones((14, L, NC)), "lw_tau": np.ones((16, L, NC))}
    out = rad.run(_cols(), {}, np.arange(NC), NC, aer=aer, sync=False)
    cols, aer_seen, kw = rad._inner.seen
    assert kw == {"sync": False}
    assert cols["prsi"].shape == (L + 5, NC) and cols["prsl"].shape == (L + 4, NC)
    p = cols["prsi"][:, 0]
    assert np.all(np.diff(p) < 0) and p[-1] == pytest.approx(_Inner.lw["press_ref_min"])
    assert np.all((cols["prsl"][L:] < cols["prsi"][L:-1]) & (cols["prsl"][L:] > cols["prsi"][L + 1:]))
    for k in ("qc", "qi", "qr", "qs", "cnvw"):
        assert np.all(cols[k][L:] == 0.0) and np.all(cols[k][:L] == 1.0e-6)
    assert np.all(cols["q"][L:] == 3.0e-6)
    assert np.all(np.isfinite(cols["tgrs"])) and np.all((cols["tgrs"][L:] > 150.0) & (cols["tgrs"][L:] < 320.0))
    assert np.all(cols["o3"][L:] > 0.0)
    np.testing.assert_array_equal(cols["tgrs"][:L], _cols()["tgrs"])
    assert aer_seen["sw_tau"].shape == (14, L + 4, NC) and np.all(aer_seen["sw_tau"][:, L:] == 0.0)
    assert out["htrsw"].shape == (L, NC) and out["fswd"].shape == (L + 1, NC)
    np.testing.assert_array_equal(out["htrsw"], np.arange((L + 4) * NC, dtype=float).reshape(L + 4, NC)[:L])
    assert out["sfcdsw"].shape == (NC,) and out["topflw_up"][0] == 240.0


@pytest.mark.parametrize("raw", ["-1", "33", "two"])
def test_a_bad_count_is_refused_by_name(monkeypatch, raw):
    monkeypatch.setenv(lid.ENV, raw)
    with pytest.raises(ValueError, match=lid.ENV):
        lid.lid_layers("fast")


def test_strict_numerics_the_fast_radiation_and_the_derivative_refuse_it(monkeypatch):
    monkeypatch.setenv(lid.ENV, "4")
    with pytest.raises(ValueError, match="strict"):
        lid.build(_Inner, L, numerics="strict")
    with pytest.raises(ValueError, match="RRTMGP v2"):
        lid.refuse_on_fast_float("fast")
    with pytest.raises(ValueError, match="derivative"):
        lid.refuse_in_derivative("GFS_radiation twin")


def test_a_model_top_at_the_table_floor_has_no_room(monkeypatch):
    monkeypatch.setenv(lid.ENV, "2")
    rad = lid.build(_Inner, L, numerics="fast")
    cols = _cols()
    cols["prsi"][-1] = 1.0
    with pytest.raises(ValueError, match="no layer fits"):
        rad.run(cols, {}, np.arange(NC), NC)

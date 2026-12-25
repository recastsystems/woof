"""Radiation layers above the gfs_v17 model top (WOOF_GFS_V17_RAD_LID_LAYERS): on by default for a low model top.

Off, the radiation object is the one the host always built; on, the column the radiation sees is closed above the
model top and the model's layers get their share of the result. Run on the CPU with numpy standing in for the card;
the binary32 RRTMGP v2 kernel's own closed column is compared with the wrapper's on a card.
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
    monkeypatch.setenv("WOOF_ICE_SIZE", "0")               # compiles a unit of its own (tests/test_ice_size_gfs_v17.py)


def test_off_builds_the_radiation_the_host_always_built():
    rad = lid.build(_Inner, L, numerics="fast", precision="single", data_dir="x")
    assert type(rad) is _Inner and rad.nlay == L and rad.kw == {"precision": "single", "data_dir": "x"}
    lid.refuse_in_derivative("twin")


def test_a_low_model_top_is_closed_by_default_and_a_high_one_or_strict_is_not(monkeypatch):
    low, high = 1143.0, 1.1                             # the 55-level grid's top and the 127-level grid's (Pa)
    assert lid.lid_layers("fast", low) == lid.DEFAULT_LAYERS > 0
    assert lid.lid_layers("fast", high) == 0 and lid.lid_layers("strict", low) == 0 and lid.lid_layers("fast") == 0
    rad = lid.build_v2(_Inner, L, numerics="fast", top_pa=low, precision="single")
    assert (rad.nlay, rad.n_lid) == (L, lid.DEFAULT_LAYERS)
    monkeypatch.setenv(lid.ENV, "0")
    assert lid.lid_layers("fast", low) == 0


def test_the_v2_kernels_column_is_the_wrappers(monkeypatch):
    """The column gfs_rad_prep_v2 closes on the card, against LidClosedRadiation's, on three made columns."""
    cp = pytest.importorskip("cupy")
    import ctypes
    from woof import numerics
    from woof.core import gfs_radiation_fast as fast
    monkeypatch.setattr(numerics, "_mode", "fast")          # the test process itself runs strict
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip("no card")
        rad = lid.build_v2(fast.GfsRadiationFast, L, numerics="fast", top_pa=1143.0, precision="single")
    except (FileNotFoundError, cp.cuda.runtime.CUDARuntimeError) as e:
        pytest.skip(str(e))
    n, tot = rad.n_lid, L + rad.n_lid
    cols = _cols()
    want = lid.LidClosedRadiation(type("I", (_Inner,), {"lw": rad.lw})(tot), L, n).extend_columns(cols)
    dev = {k: cp.asarray(v, cp.float32) for k, v in cols.items()}
    dev.update(lat=cp.zeros(NC, cp.float32), lon=cp.ones(NC, cp.float32), co2=cp.full((12, 24), 4.0e-4, cp.float32))
    arena = fast._PoolRadArenaV2(cp, NC, tot, int(rad.lw["ngpt"]), int(rad.sw["ngpt"]))
    d = fast._PoolRadDescV2()
    for k in ("prsl", "tgrs", "prsi", "q", "o3", "qc", "qi", "qr", "qs", "effc", "effi", "effs", "tsfc", "lat", "lon"):
        setattr(d, k, dev[k].data.ptr)
    tab = [cp.asarray(a, cp.float32) for a in lid.climatology()]
    d.lid_tlnp, d.lid_t, d.lid_olnp, d.lid_o3 = (a.data.ptr for a in tab)
    d.co2map, d.co2_glb_cyc, d.nstp = dev["co2"].data.ptr, 4.0e-4, 1
    d.nrank, d.nlay, d.nmodel, d.lid_nt, d.lid_no = NC, tot, L, tab[0].size, tab[2].size
    desc = cp.asarray(np.frombuffer(bytes(d), np.uint8).copy())
    rad._k_prep_v2((1,), (128,), (desc, arena.scratch_dev, rad._v2_prep_const, np.int32(0), np.int32(NC), np.int32(NC)))
    got = {k: arena.bufs[k].get() for k in ("p_lay", "p_lev", "t_lay", "vmr_o3", "vmr_h2o", "cf", "lwp")}
    np.testing.assert_allclose(got["p_lev"], want["prsi"], rtol=2e-5)
    np.testing.assert_allclose(got["p_lay"], want["prsl"], rtol=2e-5)
    np.testing.assert_allclose(got["t_lay"], want["tgrs"], rtol=2e-5)
    np.testing.assert_allclose(got["vmr_o3"], want["o3"] * 0.60344763, rtol=1e-4)
    np.testing.assert_allclose(got["vmr_h2o"][L:], got["vmr_h2o"][L - 1:L].repeat(n, 0), rtol=1e-6)
    assert np.all(got["cf"][L:] == 0.0)
    assert np.all(got["lwp"][L:] == 0.0)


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


def test_strict_numerics_and_the_derivative_refuse_it(monkeypatch):
    monkeypatch.setenv(lid.ENV, "4")
    with pytest.raises(ValueError, match="strict"):
        lid.build(_Inner, L, numerics="strict")
    with pytest.raises(ValueError, match="derivative"):
        lid.refuse_in_derivative("GFS_radiation twin")


def test_a_model_top_at_the_table_floor_has_no_room(monkeypatch):
    monkeypatch.setenv(lid.ENV, "2")
    rad = lid.build(_Inner, L, numerics="fast")
    cols = _cols()
    cols["prsi"][-1] = 1.0
    with pytest.raises(ValueError, match="no layer fits"):
        rad.run(cols, {}, np.arange(NC), NC)


def test_a_run_records_the_number_of_layers_it_sets(monkeypatch):
    from woof.core import regional_speed as rs
    monkeypatch.setattr(rs, "strict_requested", lambda environ=None: False)
    assert rs.switches_set({}) == {}
    for value in ("0", "8"):
        assert rs.switches_set({lid.ENV: value}) == {lid.ENV: value}

"""The McICA cloudy-columns route gives the stock fused route's bits.

THE BREAKAGE THIS PREVENTS
--------------------------
The fused column route (rmcw_subcol_states + rmcw_walk_fill_column) made the
kissvec states and walked every (column, g-point) pair, including the columns
with no cloud at all, which are most of a radiation call.  The default route
now fills every output with its clear value, makes states and walks only the
columns with a layer at or above the cldmin floor, and stores only cloudy
cells (woof/core/kernels/rrtmg_mcica_cloudy.cu).  It is on by default, so it
must give the stock route's bits exactly, for every input the stock route
accepts.  These tests fail if:

* a kissvec draw can reach 1.0f (the clear-column argument rests on it);
* the cloudy route differs by one bit from the stock fused kernels on decks
  that mix clear columns, NaN, negative, sub-cldmin, exact-cldmin and exact-1
  fractions, with and without precomputed states (both state kinds);
* a physics knob that edits rrtmg_mcica_wrf.cu still takes the cloudy route
  (its kernels do not carry the knob's edit);
* the default fused route stops taking the cloudy kernels (the speed-up would
  be gone without any test noticing).
"""
from __future__ import annotations

import numpy as np
import pytest

from woof.core import rrtmg_mcica as M

try:
    import cupy as cp
    _GPU_OK = cp.cuda.runtime.getDeviceCount() > 0
except Exception:                                  # pragma: no cover
    cp = None
    _GPU_OK = False

pytestmark = [pytest.mark.gpu,
              pytest.mark.skipif(not _GPU_OK, reason="no CUDA GPU / cupy")]


def _deck(side, ncol, nlay, seed, clear_share):
    """A valid deck in which ``clear_share`` of the columns hold no cloud at
    or above the floor (zeros, sub-cldmin values, negatives or NaN), and the
    rest mix every edge value of the floor and of full cover."""
    rng = np.random.default_rng(seed)
    nbnd = M.NBNDSW if side == "sw" else M.NBNDLW
    psfc = rng.uniform(935.0, 1035.0, ncol)
    ptop = rng.uniform(30.0, 90.0, ncol)
    w = rng.uniform(0.2, 1.8, (ncol, nlay - 1))
    w = w / w.sum(axis=1, keepdims=True) * (psfc - ptop)[:, None]
    play = np.empty((ncol, nlay), np.float64)
    play[:, 0] = psfc
    play[:, 1:] = psfc[:, None] - np.cumsum(w, axis=1)
    play = play.astype(np.float32)

    cldmin = np.float32(1.0e-20)
    cf = rng.random((ncol, nlay)).astype(np.float32)
    z = rng.random((ncol, nlay))
    cf[z < 0.40] = np.float32(0.0)
    cf[(z >= 0.40) & (z < 0.45)] = np.float32(1.0)
    cf[(z >= 0.45) & (z < 0.48)] = cldmin                       # at the floor
    cf[(z >= 0.48) & (z < 0.51)] = np.nextafter(cldmin, np.float32(0.0))
    clear = rng.random(ncol) < clear_share
    kinds = rng.integers(0, 4, ncol)
    for c in np.flatnonzero(clear):
        row = np.zeros(nlay, np.float32)
        if kinds[c] == 1:
            row[:] = np.nextafter(cldmin, np.float32(0.0))
        elif kinds[c] == 2:
            row[::3] = np.float32(-0.25)
        elif kinds[c] == 3:
            row[nlay // 2] = np.float32(np.nan)
        cf[c] = row
    # One cloudy column whose only cloud is a single layer exactly at the floor.
    c = int(np.flatnonzero(~clear)[0]) if (~clear).any() else 0
    cf[c] = 0.0
    cf[c, nlay - 2] = cldmin

    def f32(lo, hi, shape):
        return rng.uniform(lo, hi, shape).astype(np.float32)

    kwargs = dict(
        iplon=1, ncol=ncol, nlay=nlay, icld=2,
        permuteseed=(M.SW_PERMUTESEED if side == "sw" else M.LW_PERMUTESEED),
        irng=0, play=play, cldfrac=cf,
        ciwp=f32(0.0, 90.0, (ncol, nlay)), clwp=f32(0.0, 220.0, (ncol, nlay)),
        cswp=f32(0.0, 40.0, (ncol, nlay)), rei=f32(5.0, 130.0, (ncol, nlay)),
        rel=f32(2.5, 60.0, (ncol, nlay)), res=f32(5.0, 130.0, (ncol, nlay)),
        tauc=f32(0.0, 40.0, (nbnd, ncol, nlay)),
        hgt=np.cumsum(f32(50.0, 400.0, (ncol, nlay)), axis=1).astype(np.float32),
        idcor=1, juldat=200, lat=np.float32(35.0))
    if side == "sw":
        kwargs.update(ssac=f32(0.3, 1.0, (nbnd, ncol, nlay)),
                      asmc=f32(-0.3, 0.95, (nbnd, ncol, nlay)),
                      fsfc=f32(0.0, 1.0, (nbnd, ncol, nlay)))
    return kwargs


def _call(side, kwargs):
    fn = M.gpu_generate_sw_subcolumns if side == "sw" else M.gpu_generate_lw_subcolumns
    return fn(**kwargs)


def _bits_equal(got, want, tag):
    assert set(got) == set(want), tag
    for name in want:
        a = got[name].view(cp.uint32)
        b = want[name].view(cp.uint32)
        bad = int(cp.count_nonzero(a != b))
        assert bad == 0, f"{tag}/{name}: {bad} of {a.size} words differ from the stock route"


def test_no_kissvec_draw_reaches_one():
    M.mcica_gpu_preflight()
    best = cp.zeros(1, dtype=cp.uint32)
    M._mcica_cloudy_kernel("rmcw_draw_bound")((4096,), (256,), (best,))
    bits = int(best.get()[0])
    largest = np.array([bits], np.uint32).view(np.float32)[0]
    assert bits < 0x3F800000, f"a kissvec draw reaches {largest!r}"


@pytest.mark.parametrize("side", ["lw", "sw"])
@pytest.mark.parametrize("clear_share", [0.0, 0.83, 1.0])
def test_cloudy_route_equals_stock_route(side, clear_share, monkeypatch):
    ncol, nlay = 2300, 51
    kwargs = _deck(side, ncol, nlay, seed=4100 + int(clear_share * 100), clear_share=clear_share)
    kwargs.update(layout="column", ncol_chunk=1000)
    ngpt = M.NGPTSW if side == "sw" else M.NGPTLW
    play_d = cp.asarray(kwargs["play"])
    cldf_d = cp.asarray(kwargs["cldfrac"])

    monkeypatch.setattr(M, "mcica_cloudy_route", lambda: False)
    stock = _call(side, kwargs)
    stock_states = M.gpu_subcolumn_states(ncol, nlay, ngpt, kwargs["permuteseed"], play_d)
    stock_win = _call(side, dict(kwargs, states=stock_states))
    _bits_equal(stock_win, stock, f"{side}/stock states")
    monkeypatch.undo()

    assert M.mcica_cloudy_route() is True
    _bits_equal(_call(side, kwargs), stock, f"{side}/cloudy")
    # Full states (made by the stock kernel) walked by the cloudy kernel.
    _bits_equal(_call(side, dict(kwargs, states=stock_states)), stock, f"{side}/cloudy+full states")
    # Cloudy-only states, as the legacy device prep makes them, window by window.
    states = M.gpu_subcolumn_states(ncol, nlay, ngpt, kwargs["permuteseed"], play_d, cldf_d)
    for w0, w1 in ((0, 1000), (1000, 1001), (1001, ncol)):
        win = dict(kwargs, ncol=w1 - w0, states=states[w0:w1])
        for k, v in kwargs.items():
            if isinstance(v, np.ndarray) and v.ndim == 2:
                win[k] = v[w0:w1]
            elif isinstance(v, np.ndarray) and v.ndim == 3:
                win[k] = np.ascontiguousarray(v[:, w0:w1])
        got = _call(side, win)
        _bits_equal(got, {k: v[w0:w1] for k, v in stock.items()}, f"{side}/cloudy states {w0}-{w1}")


def test_a_knob_that_edits_the_walk_keeps_the_stock_route(monkeypatch):
    from woof import physics_params
    assert M.mcica_cloudy_route() is True
    monkeypatch.setattr(physics_params, "edit_kernel_source",
                        lambda module, text, **kw: text + "\n// edited\n" if module == "rrtmg_mcica_wrf" else text)
    assert M.mcica_cloudy_route() is False
    used = []
    real = M._mcica_cloudy_kernel
    monkeypatch.setattr(M, "_mcica_cloudy_kernel", lambda name: used.append(name) or real(name))
    kwargs = _deck("lw", 300, 51, seed=7, clear_share=0.5)
    _call("lw", dict(kwargs, layout="column"))
    M.gpu_subcolumn_states(300, 51, M.NGPTLW, kwargs["permuteseed"],
                           cp.asarray(kwargs["play"]), cp.asarray(kwargs["cldfrac"]))
    assert used == []


def test_the_default_fused_route_takes_the_cloudy_kernels(monkeypatch):
    used = []
    real = M._mcica_cloudy_kernel
    monkeypatch.setattr(M, "_mcica_cloudy_kernel", lambda name: used.append(name) or real(name))
    kwargs = _deck("sw", 300, 51, seed=8, clear_share=0.5)
    _call("sw", dict(kwargs, layout="column"))
    assert used == ["rmcw_subcol_states_cloudy", "rmcw_walk_fill_column_cloudy"]
    used.clear()
    M.gpu_subcolumn_states(300, 51, M.NGPTSW, kwargs["permuteseed"],
                           cp.asarray(kwargs["play"]), cp.asarray(kwargs["cldfrac"]))
    assert used == ["rmcw_subcol_states_cloudy"]


def test_the_cloudy_kernels_keep_their_state_in_registers():
    from cupy.cuda import driver
    for name in M.MCICA_CLOUDY_KERNEL_NAMES:
        fn = M._mcica_cloudy_kernel(name)
        frame = int(driver.funcGetAttribute(driver.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, fn.ptr))
        assert frame <= 512, f"{name}: local frame {frame} B exceeds the 512 B bound of the stock kernels"


def test_the_stock_module_source_is_unchanged():
    """The cloudy kernels compile in their own module: the stock module's
    source is rrtmg_mcica_wrf.cu alone, as before."""
    import pathlib
    kdir = pathlib.Path(M.__file__).parent / "kernels"
    assert M._mcica_wrf_source() == (kdir / "rrtmg_mcica_wrf.cu").read_text(encoding="utf-8")
    assert "rmcw_walk_fill_column_cloudy" not in M._mcica_wrf_source()

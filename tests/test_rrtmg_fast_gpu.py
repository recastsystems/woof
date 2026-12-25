"""GPUWM_RRTMG_FAST on a card: the fast legacy shortwave module stays close to the ordinary one
on WRF's own oracle columns, and leaves the ordinary module and its results untouched.

THE BREAKAGE THIS PREVENTS
--------------------------
* A fast kernel that is wrong rather than rounded differently: on the shortwave oracle deck the
  fast outputs must stay finite and within half a W m-2 (fluxes) and 1.2 K day-1 (heating rates) of the
  ordinary engine's, about five times the largest difference measured on an RTX 4090, on both the one-kernel
  route and the fallback route deeper columns take.
* The fast module leaking into a default call: with the switch unset after a fast call, the same
  engine must give the ordinary bits again.
* A per-call race or stale state in the one-block-per-column kernel: two fast runs must agree
  bit for bit.

* A logic slip in the one-kernel solver hiding under the fast arithmetic's rounding: compiled
  with the ordinary IEEE words (``sw_fast_source(fast_math=False)``) the kernel must stay within
  IEEE_BOUNDS of the ordinary engine, about ten times tighter than BOUNDS.

The oracle deck runs ``aer_opt = 0``, so the kernel's aerosol path (the clear pass's direct beam
with aerosol layers) is not checked here.  The longwave twin's numbers are checked on the
real-profile adapter by tests/test_rrtmg_legacy_wiring.py
(``test_fast_longwave_stays_close_to_the_ordinary_route``); its source assembly by
test_rrtmg_fast_switch.py.
"""
from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
try:
    cp.cuda.runtime.getDeviceCount()
except Exception:                                     # pragma: no cover
    pytest.skip("no CUDA device", allow_module_level=True)

pytestmark = pytest.mark.gpu

from test_rrtmg_sw_cuda import OUT_KEYS, _deck_groups, _group_inputs, _run_batched  # noqa: E402

from woof.core import rrtmg_fast  # noqa: E402

#: Largest |fast - ordinary| allowed per output on the oracle deck: about five times the largest
#: measured on an RTX 4090 (0.087 W m-2 for a flux, 0.23 K day-1 for swhrc).
BOUNDS = {"flux": 0.5, "hr": 1.2}

#: The same with the fused kernel compiled in the ordinary IEEE words (see the IEEE test): the
#: largest measured on a 24 GB card of compute capability 8.9 was 7.3e-4 W m-2 for a flux and
#: 7.7e-3 K day-1 for a heating rate.
IEEE_BOUNDS = {"flux": 0.05, "hr": 0.05}


def _host(out):
    return {k: np.asarray(cp.asnumpy(v) if isinstance(v, cp.ndarray) else v) for k, v in out.items()}


def _run_all(monkeypatch, fast):
    from woof import numerics
    monkeypatch.setattr(numerics, "_mode", None)
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.delenv("GPUWM_WRF_EXACT", raising=False)
    if fast:
        monkeypatch.setenv(rrtmg_fast.ENV, "1")
    else:
        # The ordinary module: since 3.0.13 the fast form is the fast-numerics default, so it is turned off by name.
        monkeypatch.setenv(rrtmg_fast.ENV, "0")
    res = {}
    for key, cs in _deck_groups().items():
        res[key] = _host(_run_batched(cs, _group_inputs(cs, rep=37)))
    return res


def _worst(fast, ordinary):
    worst = {}
    for key in ordinary:
        for k in OUT_KEYS:
            a, b = fast[key][k].astype(np.float64), ordinary[key][k].astype(np.float64)
            assert np.isfinite(a).all(), f"{k}: non-finite fast output"
            worst[k] = max(worst.get(k, 0.0), float(np.max(np.abs(a - b))) if a.size else 0.0)
    return worst


def _check(worst, bounds=BOUNDS):
    print("largest |fast - ordinary| per output:", {k: f"{v:.4g}" for k, v in worst.items()})
    for k, v in worst.items():
        bound = bounds["hr"] if k.startswith("hr") else bounds["flux"]
        assert v <= bound, f"{k}: fast differs from ordinary by {v:.4g} > {bound}"


def test_the_fused_shortwave_logic_holds_in_ieee_words(monkeypatch):
    """The one-kernel solver compiled with the ordinary IEEE arithmetic words: what is left
    against the ordinary engine is the kernel's own logic and its summation order."""
    from test_rrtmg_sw_cuda import cuda
    engine = cuda()
    ordinary = _run_all(monkeypatch, fast=False)
    assemble = rrtmg_fast.sw_fast_source
    monkeypatch.setattr(rrtmg_fast, "sw_fast_source",
                        lambda code, fast_math=True: assemble(code, fast_math=False))
    monkeypatch.setattr(engine, "_fast_module", None)
    ieee = _run_all(monkeypatch, fast=True)
    # Drop the IEEE module, so a later fast call in this process compiles the real one.
    engine._fast_module = None
    _check(_worst(ieee, ordinary), IEEE_BOUNDS)


@pytest.mark.parametrize("route", ["one_kernel", "fallback"])
def test_fast_shortwave_stays_close_to_the_ordinary_engine(monkeypatch, route):
    ordinary = _run_all(monkeypatch, fast=False)
    if route == "fallback":
        # Columns too deep for the shared profiles keep the ordinary solver pair (in the fast
        # module's arithmetic).
        monkeypatch.setattr(rrtmg_fast, "SW_FUSED_SMEM_LIMIT", 0)
    fast = _run_all(monkeypatch, fast=True)
    again = _run_all(monkeypatch, fast=True)
    for key in fast:
        for k in OUT_KEYS:
            assert np.array_equal(fast[key][k].view(np.uint8), again[key][k].view(np.uint8)), (
                f"{route}/{k}: two fast runs differ")
    worst = _worst(fast, ordinary)
    assert any(v > 0.0 for v in worst.values()), "the fast route ran the ordinary arithmetic"
    _check(worst)
    back = _run_all(monkeypatch, fast=False)
    for key in back:
        for k in OUT_KEYS:
            assert np.array_equal(back[key][k].view(np.uint8), ordinary[key][k].view(np.uint8)), (
                f"{k}: the default call after a fast one is not the ordinary result")


def test_a_subclass_serving_its_own_module_writes_the_ordinary_words_under_the_default(monkeypatch):
    """THE BREAKAGE THIS PREVENTS (3.0.13 cut, 8 Dec 2026): published woof hex 0.7.5's MPAS shortwave subclasses
    CudaSW and serves its own module through its own ``_k``.  With GPUWM_RRTMG_FAST the fast-numerics default, the
    fused branch asked that module for ``rsw_spcvmc_fused_b``, which it does not carry: CUDA_ERROR_NOT_FOUND at the
    first sunlit shortwave call.  Inside WOOF-ArWen's doors with the default on, such a subclass now keeps the ordinary
    solver pair and writes, word for word, what the engine writes with GPUWM_RRTMG_FAST=0."""
    import test_rrtmg_sw_cuda as base
    from test_rrtmg_sw_oracle import tables
    from woof import numerics
    from woof.core import rrtmg_sw

    class OwnModule(rrtmg_sw.CudaSW):
        def _k(self, name):
            cp.cuda.get_current_stream().wait_event(self._tables_ready)
            return self.module.get_function(name)

    # An engine built here, not the one an earlier test of this file built under the default: that one's 64-bit parts
    # are in binary32 (woof/fp32.py), and this test is about which kernels run, not about that conversion.
    monkeypatch.setenv("WOOF_BINARY32", "0")
    monkeypatch.setattr(base, "_cuda", None)
    ordinary = _run_all(monkeypatch, fast=False)
    monkeypatch.setattr(base, "_cuda", OwnModule(tables()))
    monkeypatch.setattr(numerics, "_mode", None)
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    for name in (rrtmg_fast.ENV, "GPUWM_FWD_SPEED", "WOOF_FWD_SPEED_ALL", "GPUWM_WRF_EXACT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("WOOF_FAST_DEFAULTS", "1")  # inside one of ArWen's doors: the default is on
    monkeypatch.setenv("WOOF_BINARY32", "0")  # the ordinary words above were made without the binary32 step
    assert rrtmg_fast.enabled()
    # The deck reaches the fused branch (the one that stopped the subclass) on this card.
    assert any(rrtmg_fast.sw_fused_fits(base._flag_key(cs[0])[5]) for cs in _deck_groups().values())
    for key, cs in _deck_groups().items():
        got = _host(_run_batched(cs, _group_inputs(cs, rep=37)))
        for k in OUT_KEYS:
            assert np.array_equal(got[k].view(np.uint8), ordinary[key][k].view(np.uint8)), (
                f"{key}/{k}: the subclass with its own module did not write the ordinary words")

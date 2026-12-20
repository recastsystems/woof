"""Cloud ice whose number the transport cut to zero takes make_IceNumber before the scheme, not 5 um crystals.

Breakage this catches: on the 3.0.16 release a 3 km HRRR-started TEMPO forecast (2025-12-10 14Z,
Ohio Valley) filled its clouds with 5 um ice in 30 minutes (cloud-ice path 0.0024 to 0.220 kg m-2)
and froze out the winter stratus: the positive-definite transport leaves ice mass with a number of
exactly zero beside a strong gradient, the scheme's entry sized it at 5 um (5.6e6 crystals per kg
where the cell had 2e3), and each spike made the next step's transport cut its neighbours to zero.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu


def _fast(monkeypatch):
    from woof import numerics
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setenv("WOOF_FAST_DEFAULTS", "1")       # what an ArWen door sets
    monkeypatch.delenv("GPUWM_WRF_EXACT", raising=False)
    monkeypatch.setattr(numerics, "_mode", None)


def _state(xp, theta_m=False):
    rng = np.random.default_rng(11)
    shape = (12, 9, 10)
    temp = np.linspace(272.0, 215.0, shape[0])[:, None, None] + rng.uniform(-1.0, 1.0, shape)
    p = np.linspace(8.0e4, 2.5e4, shape[0])[:, None, None] * np.ones(shape)
    qv = np.full(shape, 1.0e-3)
    theta = temp * (1.0e5 / p) ** (287.0 / 1004.5)
    if theta_m:
        theta = theta * (1.0 + 461.6 / 287.0 * qv)
    qi = 10.0 ** rng.uniform(-9.0, -5.0, shape)
    ni = 10.0 ** rng.uniform(2.0, 5.0, shape)
    ni[rng.random(shape) < 0.2] = 0.0
    ni[rng.random(shape) < 0.05] = 1.0e-8     # below R2 in every one of these layers
    none = rng.random(shape) < 0.1
    qi[none] = np.where(rng.random(none.sum()) < 0.5, 0.0, 5.0e-13)
    f = lambda a: xp.asarray(a, dtype=xp.float32)
    return SimpleNamespace(qi=f(qi), ni=f(ni), p=f(p), thp=f(theta - 300.0), thb=f(np.full(shape[0], 300.0)),
                           qv=f(qv), use_theta_m=int(theta_m)), temp


def _cfg(mp=900, closure=True):
    return SimpleNamespace(mp_physics=mp, hydrometeor_handover_numbers=closure)


@requires_gpu
@pytest.mark.parametrize("theta_m", [False, True])
def test_only_numberless_ice_is_renumbered_and_by_make_ice_number(monkeypatch, theta_m):
    import cupy as cp
    from woof.core import microphysics
    from woof.core.thompson_entry import make_ice_number
    _fast(monkeypatch)
    state, _ = _state(cp, theta_m)
    before = state.ni.get()
    qi, p, qv = state.qi.get(), state.p.get().astype(np.float64), state.qv.get().astype(np.float64)
    theta = (state.thp.get() + state.thb.get()[:, None, None]).astype(np.float64)
    if theta_m:
        theta /= 1.0 + 461.6 / 287.0 * qv
    temp = theta * (p / 1.0e5) ** (287.0 / 1004.5)
    rho = 0.622 * p / (287.0 * temp * (qv + 0.622))
    assert microphysics.renumber_transported_ice(state, _cfg()) is True
    after = state.ni.get()
    need = (qi > 1.0e-12) & (before * rho <= 1.0e-6)
    assert need.sum() > 100 and (~need).sum() > 500
    assert np.array_equal(after[~need], before[~need])
    want = make_ice_number(qi * rho, temp) / rho
    np.testing.assert_allclose(after[need], want[need], rtol=2.0e-3)
    # the 5 um the scheme would have given: 4e5 to 1e8 times qi's number at these temperatures
    five_um = qi / (np.pi / 6.0 * 890.0) * (4.0 / 5.0e-6) ** 3 / 6.0
    assert np.median(five_um[need] / after[need]) > 1.0e3


@pytest.mark.parametrize("why, mp, closure, mode", [
    ("exact physics mode", 900, False, "fast"),
    ("strict numerics", 900, True, "strict"),
    ("Thompson, which keeps WRF's entry", 28, True, "fast"),
    ("a scheme with no such entry", 6, True, "fast"),
    ("a program that entered no WOOF-ArWen door", 900, True, "fast"),
])
def test_it_is_off(monkeypatch, why, mp, closure, mode):
    """Host arrays: a run that should leave the number alone never reaches the kernel."""
    from woof import numerics
    from woof.core import microphysics
    _fast(monkeypatch)
    monkeypatch.setenv("GPUWM_NUMERICS", mode)
    if why.startswith("a program"):
        monkeypatch.delenv("WOOF_FAST_DEFAULTS")
    monkeypatch.setattr(numerics, "_mode", None)
    monkeypatch.setattr(microphysics, "_transported_ice_number_kernel",
                        lambda: pytest.fail("renumbered under " + why))
    state, _ = _state(np)
    before = state.ni.copy()
    assert microphysics.renumber_transported_ice(state, _cfg(mp, closure)) is False
    assert np.array_equal(state.ni, before)


def _one_call(closure: bool) -> None:
    """One production TEMPO call on a column whose ice lost its number in one cell."""
    import os
    import cupy as cp
    from woof import numerics
    import test_thompson_closed_limiter_gpu as column
    os.environ["GPUWM_NUMERICS"] = "fast"
    numerics._mode = None
    from dataclasses import replace
    from woof.core import microphysics
    state, cfg = column._column_state(900)
    cfg = replace(cfg, hydrometeor_handover_numbers=closure)
    for name in ("qc", "qr", "qs", "qg", "nr"):
        getattr(state, name)[...] = 0
    # 2 percent over ice: the ice stays, and the call nucleates nothing of its own
    thb = state.thb if state.thb.ndim == 3 else state.thb[:, None, None]
    temp = (thb + state.thp) * (state.p / 1.0e5) ** (287.0 / 1004.5)
    esi = 611.2 * cp.exp(22.46 * (temp - 273.15) / (temp - 0.53))
    state.qv[...] = 1.02 * 0.622 * esi / (state.p - esi)
    state.qi[...] = 0
    state.ni[...] = 0
    state.qi[12:20] = 4.5e-8
    state.ni[12:20] = 2.0e3
    state.ni[15, 4, 5] = 0.0
    microphysics.apply(state, cfg, float(cfg.dt))
    print("NIMAX", float(state.ni[:, 4, 5].max()), float(state.ni[:, 2, 2].max()))


@requires_gpu
@pytest.mark.parametrize("closure", [True, False])
def test_a_numberless_cell_leaves_the_call_with_its_neighbours_number(closure):
    import os
    import subprocess
    import sys
    from pathlib import Path
    env = dict(os.environ, GPUWM_NUMERICS="fast", WOOF_FAST_DEFAULTS="1")
    env.pop("GPUWM_WRF_EXACT", None)
    here = Path(__file__).resolve().parent
    code = ("import sys; sys.path.insert(0, %r); import test_transported_ice_number as t; t._one_call(%r)"
            % (str(here), closure))
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=900)
    assert out.returncode == 0, out.stderr[-3000:]
    line = [l for l in out.stdout.splitlines() if l.startswith("NIMAX ")][-1]
    struck, other = (float(x) for x in line.split()[1:])
    assert other < 1.0e4
    if closure:
        assert struck < 1.0e4, struck        # a forecast's default
    else:
        assert struck > 1.0e5, struck        # WRF's entry (3.0.16's default): 5 um ice

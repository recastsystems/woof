"""TEMF with thin lowest layers (3.1): one step takes a layer to the ground's temperature and not past it.

THE BREAKAGE THIS PREVENTS.  The exchange with the ground was taken for the whole step from the layer's first temperature.
Over rough ground a layer of 4 m was overshot 17 times in 60 s; the heat flux changed sign, fed the convective wind that
fed the exchange, and after 5 steps the column was not a number.  A lowest layer of 8 m went 9 K past the ground.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from conftest import requires_gpu

pytestmark = [pytest.mark.gpu, requires_gpu]
CASES = Path(__file__).parent / "fixtures" / "temf_wrf461" / "cases-g45.bin"


def _run(monkeypatch, thinner, dt, limited=True, steps=12, rough=None):
    """The oracle's 72 columns on layers ``thinner`` times as thick, by a plain run's two kernels."""
    import woof.core.temf as temf
    from woof.verify import temf_replay
    from woof.verify.temf_oracle import read_cases
    cases = read_cases(CASES)
    object.__setattr__(cases, "dt", dt)
    f, nz, n = cases.fields, cases.nz, cases.ncol
    if rough is not None:
        f["znt"] = np.full_like(f["znt"], rough)
    z = (f["z"][:nz] - f["ht"]).astype(float)
    face = np.vstack([np.zeros((1, n)), .5 * (z[1:] + z[:-1]), 1.5 * z[-1:] - .5 * z[-2:-1]])
    on = lambda a, x: np.stack([np.interp(thinner * x[:, i], x[:, i], a[:, i].astype(float)) for i in range(n)], 1)  # noqa: E731
    if thinner != 1:
        logp = np.log(f["p8w"].astype(float))
        p = np.exp(np.stack([np.interp(thinner * z[:, i], face[:, i], logp[:, i]) for i in range(n)], 1))
        f["p8w"] = np.exp(on(logp, face)).astype(np.float32)
        for name in ("u", "v", "th", "qv", "qc"):
            f[name] = on(f[name], z).astype(np.float32)
        f["z"] = (thinner * (f["z"] - f["ht"]) + f["ht"]).astype(np.float32)
        f["p"] = p.astype(np.float32)
        f["pi"] = ((p / 1e5) ** (287 / 1004.5)).astype(np.float32)
        f["rho"] = (p / (287 * f["th"] * f["pi"] * (1 + .608 * f["qv"]))).astype(np.float32)
    ground, column = temf.launch_temf_sfclay, temf.launch_temf_pbl
    monkeypatch.setattr(temf, "launch_temf_sfclay", lambda *a, **k: ground(*a, **{**k, "dt": dt if limited else 0.0}))

    def pbl(columns, p8w, surface, *rest, **k):
        if rough is not None:
            surface["hfx"][...] = 200.0         # what the land surface wrote after the surface layer
        column(columns, p8w, surface, *rest, **{**k, "air_mass": True})
    monkeypatch.setattr(temf, "launch_temf_pbl", pbl)
    out = temf_replay.replay(cases, nsteps=steps)
    skin = cases.tsk[:steps] / f["pi"][0]
    ends = np.minimum(f["th"].min(0), skin.min(0)), np.maximum(f["th"].max(0), skin.max(0))
    return out, ends, np.hypot(f["u"], f["v"]).max()


@pytest.fixture(autouse=True)
def _plain():
    from woof.numerics import is_strict
    if is_strict():
        pytest.skip("strict numerics keep WRF's fluxes")


@pytest.mark.parametrize("thinner", [.2, .1, .05])
def test_a_thin_lowest_layer_is_not_taken_past_the_ground(monkeypatch, thinner):
    """Lowest layers of 8, 4 and 2 m in steps of 60 s.  Without the limit: 8.9 K past, and not a number twice."""
    out, (low, high), wind = _run(monkeypatch, thinner, 60.0)
    for name in ("th", "u", "v", "qv", "te_temf", "hfx", "t2"):
        assert np.isfinite(out[name]).all(), name
    past = max(float((out["th"].max((0, 1)) - high).max()), float((low - out["th"].min((0, 1))).max()))
    assert past < 1.5, past
    assert np.hypot(out["u"], out["v"]).max() <= wind + .01


def test_a_level_under_the_roughness_height_stays_a_number(monkeypatch):
    """A lowest level of 0.4 m over ground as rough as 0.5 m: the log law has no value there, and WRF's took its logarithm."""
    out, _, _ = _run(monkeypatch, .01, 20.0, rough=.5)
    bad = {name for name in out if not np.isfinite(out[name]).all()}
    assert not bad, bad


def test_the_grids_forecasts_use_are_not_touched(monkeypatch):
    """A lowest layer of 38 m, 72 columns from calm to 25 m/s: every word as without the limit."""
    with monkeypatch.context() as patch:
        free, _, _ = _run(patch, 1, 60.0, limited=False)
    out, _, _ = _run(monkeypatch, 1, 60.0)
    assert {k for k in out if not np.array_equal(out[k], free[k], equal_nan=True)} == set()

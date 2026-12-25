# SPDX-License-Identifier: Apache-2.0
"""The derivative of a TEMPO call to a condensate that is absent or a trace (``woof.ad.tempo_gfs.clear_air``).

THE BREAKAGE: TEMPO sets a mixing ratio at or below 1e-12 to zero first, so its derivative at no cloud, rain, ice, snow or
graupel was exactly zero, and an analysis could never add any.  0.3 g/kg of cloud water in 2,005 clear cells cooled them by
0.73 K in one 100 s call and the derivative said 0.  And where a cell held a trace of rain, under a millionth of a kilogram in
a kilogram, the derivative was that of the trace: up to a hundred times the forecast's change, and of the other sign.  Read
with a little of all five in place, rain below 0 C froze onto ice and snow that are not there and warmed the air by 0.3 K for
each g/kg, where the forecast cools it by 0.05 to 0.08."""
from __future__ import annotations

import numpy as np
import pytest

from woof.ad.tempo_gfs import clear_air as CA

FIELDS = ("t", "qv", *CA.CONDENSATE)


def _toy(f):
    """A linear map per cell whose rows know only what is present, as the twin's do: (tangent, adjoint)."""
    keep = {k: 1.0 if k in ("t", "qv") else (f[k] > CA.TRACE_AMOUNT).astype(float) for k in FIELDS}
    # a slope that grows as the amount goes to nothing, as that of a trace of rain does
    gain = {k: (j + 1) * (1.0 if k in ("t", "qv") else 1.0 + (1e-6 / (f[k] + 1e-9)) ** 0.8) for j, k in enumerate(FIELDS)}

    def tangent(x):
        return {"t": sum(gain[k] * keep[k] * x[k] for k in FIELDS), "qv": x["qv"] + keep["qc"] * x["qc"],
                "sfc": {"rain": (keep["qr"] * x["qr"]).sum(axis=0)}}

    def adjoint(y):
        out = {k: gain[k] * keep[k] * y["t"] for k in FIELDS}
        out["qv"] = out["qv"] + y["qv"]
        out["qc"] = out["qc"] + keep["qc"] * y["qv"]
        out["qr"] = out["qr"] + keep["qr"] * y["sfc"]["rain"]
        return out
    return tangent, adjoint


def _state(rng):
    f = {k: rng.random((6, 9)) * 1e-3 for k in FIELDS}
    for k in CA.CONDENSATE:
        f[k][rng.random((6, 9)) < 0.4] = 0.0
        trace = rng.random((6, 9)) < 0.4
        f[k][trace] = 10.0 ** rng.uniform(-11, -7, int(trace.sum()))
    return f


def _sweep(f, x, adjoint):
    return _toy(f)[1 if adjoint else 0](x)


def test_absent_condensate_has_the_derivative_from_above_and_the_pair_stays_a_transpose():
    rng = np.random.default_rng(1)
    f = _state(rng)
    dx = {k: rng.standard_normal((6, 9)) for k in FIELDS}
    y = {"t": rng.standard_normal((6, 9)), "qv": rng.standard_normal((6, 9)), "sfc": {"rain": rng.standard_normal(9)}}
    tl = CA.derivative(np, _sweep, f, dx, False, CA.CLEAR_AIR_AMOUNT)
    ad = CA.derivative(np, _sweep, f, y, True, CA.CLEAR_AIR_AMOUNT)
    lhs = (tl["t"] * y["t"]).sum() + (tl["qv"] * y["qv"]).sum() + (tl["sfc"]["rain"] * y["sfc"]["rain"]).sum()
    assert lhs == pytest.approx(sum((ad[k] * dx[k]).sum() for k in FIELDS), rel=1e-12)
    own = _sweep(f, y, True)
    for k in CA.CONDENSATE:
        amount = CA.amounts(CA.CLEAR_AIR_AMOUNT)[k]
        absent, small = f[k] <= CA.TRACE_AMOUNT, f[k] < CA.CLEAR_AIR_AMOUNT
        assert absent.any() and (small & ~absent).any() and not small.all()
        assert np.all(own[k][absent] == 0.0) and np.all(ad[k][absent] != 0.0), k
        at = _sweep({**f, k: np.full((6, 9), amount)}, y, True)[k]
        assert np.array_equal(ad[k][small], at[small]), k                         # a trace reads what an absent one reads
        assert np.array_equal(ad[k][~small], own[k][~small]), k                   # what is present reads its own state
    assert np.array_equal(ad["t"], own["t"]) and np.array_equal(ad["qv"], own["qv"])


def test_rain_is_read_beside_no_ice_snow_or_graupel_that_is_not_there():
    """A toy call in which rain freezes when anything frozen is beside it, and evaporates when nothing is."""
    def sweep(f, x, adjoint):
        frozen = (f["qi"] > 0) | (f["qs"] > 0) | (f["qg"] > 0)
        slope = np.where(frozen, 333.0, -70.0) * (f["qr"] > CA.TRACE_AMOUNT)
        if adjoint:
            return {k: x["t"] if k == "t" else slope * x["t"] if k == "qr" else 0.0 * x["t"] for k in FIELDS}
        return {"t": x["t"] + slope * x["qr"]}
    f = {k: np.zeros((1, 3)) for k in FIELDS}
    f["qs"][0, 1] = 1e-4                                                          # the second cell has snow of its own
    one = {k: np.ones((1, 3)) if k in ("t", "qr") else np.zeros((1, 3)) for k in FIELDS}
    assert CA.derivative(np, sweep, f, one, True, CA.CLEAR_AIR_AMOUNT)["qr"].tolist() == [[-70.0, 333.0, -70.0]]
    assert CA.derivative(np, sweep, f, one, False, CA.CLEAR_AIR_AMOUNT)["t"].tolist() == [[-69.0, 334.0, -69.0]]


def test_amount_zero_is_the_twins_own_derivative():
    rng = np.random.default_rng(2)
    f, y = _state(rng), {"t": np.ones((6, 9)), "qv": np.ones((6, 9)), "sfc": {"rain": np.ones(9)}}
    a, b = CA.derivative(np, _sweep, f, y, True, 0.0), _sweep(f, y, True)
    assert all(np.array_equal(a[k], b[k]) for k in FIELDS)


@pytest.mark.parametrize("amount", [-1.0, 1e-13, float("nan"), float("inf")])
def test_an_amount_tempo_would_drop_is_refused(amount):
    with pytest.raises(ValueError, match="clear_air_amount"):
        CA.checked_amount(amount)


@pytest.mark.gpu
@pytest.mark.parametrize("trace", [0.0, 1e-10, 1e-8])
def test_condensate_added_to_clear_columns_changes_them_by_what_the_derivative_says(monkeypatch, trace):
    cp = pytest.importorskip("cupy")
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip("needs a CUDA card")
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("needs a CUDA card")
    monkeypatch.setenv("WOOF_GFS_V17_ANALYTICAL_AD", "1")                        # the binary32 twin, on the default column
    from woof.ad.tempo_gfs.phase2 import SPECIES, TempoPhase2
    rng = np.random.default_rng(3)
    nz, n = 50, 64
    zi = np.linspace(0.0, 20000.0, nz + 1)[:, None] * np.ones((1, n))
    zm = 0.5 * (zi[1:] + zi[:-1])
    t = np.maximum(300.0 - 6.5e-3 * zm, 215.0) + rng.standard_normal((1, n))
    p = 1.0e5 * np.exp(-zm / 7500.0)
    es = 611.2 * np.exp(17.67 * (t - 273.15) / (t - 29.65))
    f32 = lambda a: cp.asarray(np.ascontiguousarray(a, dtype=np.float32))   # noqa: E731
    state = (f32(t * (1.0e5 / p) ** 0.2857), f32(p), f32(zi), f32(np.zeros((nz + 1, n))))
    species = {k: f32(np.zeros((nz, n))) for k in SPECIES}
    species["qv"] = f32(0.4 * 0.622 * es / (p - es) * (zm < 12000.0) + 1e-6)
    if trace:
        for k in CA.CONDENSATE:
            species[k] = f32(np.full((nz, n), trace))
    scheme = TempoPhase2(nz, 60.0, tile=n)
    rec = scheme.forward(*state, species)
    grad = scheme.ad(rec, cp.ones((nz, n)), {k: cp.zeros((nz, n)) for k in SPECIES}, None)["species"]
    warm, cold = f32((zm > 500.0) & (t > 274.0)), f32((t < 272.0) & (t > 253.0))
    for k in CA.CONDENSATE:
        for where, layer in (("above 0 C", warm), ("-20 to 0 C", cold)):
            moved = scheme.forward(*state, {**species, k: species[k] + cp.float32(3e-5) * layer})
            change = float((moved["theta"].astype(cp.float64) - rec["theta"].astype(cp.float64)).sum())
            said = float((grad[k] * layer).sum()) * 3e-5
            # snow and graupel melt and evaporate with a power of their amount, so one slope answers for them less well
            assert said == pytest.approx(change, rel=0.12 if k in ("qc", "qr", "qi") else 0.5), (k, where)

# SPDX-License-Identifier: Apache-2.0
"""The gfs_v17 SA-TKE-EDMF slot twin against its forward's own source in binary128 (Satmedmfvdifq.forward_difference_hp).

THE BREAKAGE THIS PREVENTS: satmedmfvdifq forms its temperature tendency as (f1 - t1) * rdt plus the dissipative
heating, so the binary64 forward keeps ulp(T) / dt of each word; above the boundary layer a finite difference of it
read the twin's correct tangent as wrong on real 60 km columns, and could as well have read a wrong one as right.
The engine's probe evaluates the same column source in binary128, where a difference resolves every word: the
twin's tangent must agree with it at every word that sits on no switch, and a tangent off by one part in 1e4
must fail.

Needs a card (the twin's generated kernels), the engine with the probe, and a C++ compiler with libquadmath for it;
skips with the reason otherwise.
"""
from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
pytestmark = pytest.mark.gpu

G, RD, CP = 9.80665, 287.05, 1004.6
NT = 10


def _card_or_skip():
    try:
        cp.cuda.Device(0).compute_capability
    except Exception:
        pytest.skip("no card")


def _probe_or_skip():
    SP = pytest.importorskip("woof.ad.gfs_v17.satmedmf_host_probe")
    from woof.ad.gfsv17_drag_photochem.host_probe import HostProbeUnavailable
    try:
        SP.library("binary128")
    except HostProbeUnavailable as e:
        pytest.skip(str(e)[:200])
    return SP


def _pool(n=48, k=40, seed=0):
    """The slot's inputs by CCPP name, (level, column): daytime boundary layers under a stable troposphere, the
    diffused tracers in GFS v17 TEMPO's order (vapour first, TKE at NT - 1, ozone last)."""
    from woof.hex.ad import gfs_v17_twins as T
    rng = np.random.default_rng(seed)
    ps = 1.0e5 + 500.0 * rng.standard_normal(n)
    sig = np.linspace(1.0, 0.02, k + 1) ** 1.6
    prsi = sig[:, None] * ps[None, :]
    prsl = 0.5 * (prsi[1:] + prsi[:-1])
    tsfc = 296.0 + rng.standard_normal(n)
    zi = np.zeros((k + 1, n))
    zl = np.zeros((k, n))
    t = np.zeros((k, n))
    for j in range(k):
        tj = np.maximum(tsfc - 6.5e-3 * zi[j], 212.0)
        dz = RD * tj / G * np.log(prsi[j] / prsi[j + 1])
        zl[j] = zi[j] + 0.5 * dz
        zi[j + 1] = zi[j] + dz
        t[j] = np.maximum(tsfc - 6.5e-3 * zl[j], 212.0) + 0.05 * rng.standard_normal(n)
    q = np.zeros((NT, k, n))
    q[0] = 1.2e-2 * np.exp(-zl / 2500.0) + 3e-6
    q[NT - 2] = 0.3 * np.exp(-zl / 800.0) + 1e-4
    q[NT - 1] = 5e-8 + 6e-6 * np.exp(-((zl - 22000.0) / 6000.0) ** 2)
    u = 4.0 + 12.0 * (1 - np.exp(-zl / 3000.0)) + 0.2 * rng.standard_normal((k, n))
    v = 1.0 + 3.0 * (1 - np.exp(-zl / 5000.0)) + 0.2 * rng.standard_normal((k, n))
    sfc = {"psk": (ps / 1.0e5) ** (RD / CP), "rbsoil": np.full(n, -0.05), "zorl": np.full(n, 5.0), "tsea": tsfc + 2.0,
           "heat": np.full(n, 0.08), "evap": np.full(n, 6e-5), "stress": 0.09 + 0.01 * rng.random(n),
           "spd1": np.hypot(u[0], v[0]), "u10m": 0.7 * u[0], "v10m": 0.7 * v[0], "fm": np.full(n, 9.0),
           "fh": np.full(n, 7.5), "xmu": np.ones(n), "garea": np.full(n, 3.6e9), "zvfun": np.full(n, 0.4),
           "sigmaf": np.full(n, 0.5)}
    col = {"u": u, "v": v, "t": t, "swh": 2e-5 * np.exp(-zl / 8000.0), "hlw": -2.5e-5 * np.ones((k, n)), "prsi": prsi,
           "prsl": prsl, "prslk": (prsl / 1.0e5) ** (RD / CP), "phii": G * zi, "phil": G * zl}
    f = {std: cp.asarray(col[key]) for key, std in T.COLS}
    f.update({std: cp.asarray(sfc[key]) for key, std in T.SFC})
    f[T.VD] = cp.asarray(q)
    f["timestep_for_physics"] = 360.0
    f["index_of_turbulent_kinetic_energy_in_tracer_concentration_array"] = NT - 1
    return f


class _Deriv(dict):
    """A derivative pool for one slot call: zeros of each field's shape on first use."""

    def __init__(self, shapes):
        super().__init__()
        self.shapes = shapes

    def __call__(self, std):
        if std not in self:
            self[std] = cp.zeros(self.shapes[std], dtype=cp.float64)
        return self[std]


def _shapes(f, k, n):
    from woof.hex.ad import gfs_v17_twins as T
    s = {std: a.shape for std, a in f.items() if hasattr(a, "shape")}
    s.update({std: (k, n) for _, std in T.OUTS})
    s.update({T.TVD: (NT, k, n), "atmosphere_boundary_layer_thickness": (n,), T.TKEI: (k + 1, n)})
    s.update({std: (n,) for std in T.FLUX})
    return s


@pytest.mark.parametrize("name", ["Monin_Obukhov_similarity_function_for_heat", "air_temperature", "x_wind"])
def test_tangent_agrees_with_the_binary128_forward_and_a_spoiled_one_fails(name):
    _card_or_skip()
    _probe_or_skip()
    from woof.ad.gfs_v17 import hp_judge as J
    from woof.hex.ad import gfs_v17_twins as T
    f = _pool()
    k, n = f["air_temperature"].shape
    tw = T.Satmedmfvdifq()
    rng = cp.random.default_rng(5)
    x = f[name]
    v = rng.standard_normal(x.shape) * (cp.abs(x) + 1e-3 * float(cp.sqrt(cp.mean(x * x)))) * (0.3 if x.ndim == 1 else 1.0)
    d = _Deriv(_shapes(f, k, n))
    d(name)[...] = v
    tw.tl(f, d)
    fd = tw.forward_difference_hp(f, name, v, (1e-6, 1e-8))
    fwd = tw.forward_difference_hp(f, name, v, (1e-8,), side=1)[1e-8]
    bwd = tw.forward_difference_hp(f, name, v, (1e-8,), side=-1)[1e-8]
    judged = 0
    for o in (std for _, std in T.OUTS):
        tl = cp.asnumpy(d(o))
        assert fd[1e-8][o].shape == tl.shape
        j = J.judge_pair(tl, fd[1e-8][o], fd[1e-6][o], fwd[o], bwd[o])
        assert j["pass"], (o, j)
        assert j["wrong"] + j["corner_off_a_tie"] <= 1e-4 * j["words"], (o, j)
        judged += j["agree"]
    assert judged > 0.9 * 5 * k * n
    # the temperature tendency's tangent off by one part in 1e4: fails against binary128
    o = "tendency_of_air_temperature"
    j = J.judge_pair(cp.asnumpy(d(o)) * (1 + 1e-4), fd[1e-8][o], fd[1e-6][o], fwd[o], bwd[o])
    assert not j["pass"] and j["wrong"] > 100                # every word over the tangent's own rounding floor


def test_an_input_the_slot_does_not_read_is_refused_by_name():
    _card_or_skip()
    _probe_or_skip()
    from woof.hex.ad import gfs_v17_twins as T
    f = _pool(n=8)
    with pytest.raises(KeyError, match="not an active input"):
        T.Satmedmfvdifq().forward_difference_hp(f, "surface_air_pressure", cp.zeros(8))

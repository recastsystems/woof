"""The fast legacy shortwave's two-stream layer where the sun's cosine meets the layer's own 1/k.

RRTMG's reftra (Meador and Weaver 1980, with Zdunkowski's coefficients) divides the direct beam's reflectance and
transmittance by 1 - (k mu0)^2, which both numerators hold as well. The arithmetic divides it out only up to the errors of
its two exponentials, so beside k mu0 = 1 a layer hands out a wrong share of the beam. The layer kernel of the module the
default run compiles is held to the same formula worked in 60 digits."""

from decimal import Decimal, localcontext

import numpy as np
import pytest

pytestmark = pytest.mark.gpu
cp = pytest.importorskip("cupy")

from woof.core import rrtmg_fast  # noqa: E402

PROBE = """
extern "C" __global__ void two_stream_probe(int n, const float* tab, const float* tau, const float* w, const float* g,
                                            const float* mu, float* r, float* t)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    real a, b, c, d;
    rsw_reftra_layer(true, g[i], mu[i], tau[i], w[i], tab + RSW_T_EXP_TBL, a, b, c, d);
    r[i] = a;
    t[i] = c;
}
"""


def exact(tau, w, g, mu):
    """(reflectance, direct plus diffuse transmittance) of one layer in 60 digits."""
    with localcontext() as context:
        context.prec = 60
        tau, w, g, mu = (Decimal(float(x)) for x in (tau, w, g, mu))
        g1, g2, g3 = (8 - w * (5 + 3 * g)) / 4, 3 * w * (1 - g) / 4, (2 - 3 * mu * g) / 4
        g4 = 1 - g3
        a1, a2, k = g1 * g4 + g2 * g3, g1 * g3 + g2 * g4, (g1 * g1 - g2 * g2).sqrt()
        r, up, down, beam = k * mu, (k * tau).exp(), (-k * tau).exp(), (-tau / mu).exp()
        den = (1 - r * r) * ((k + g1) * up + (k - g1) * down)
        refl = w * ((1 - r) * (a2 + k * g3) * up - (1 + r) * (a2 - k * g3) * down - 2 * k * (g3 - a2 * mu) * beam) / den
        tran = beam - w * (beam * ((1 + r) * (a1 + k * g4) * up - (1 - r) * (a1 - k * g4) * down)
                           - 2 * k * (g4 + a1 * mu)) / den
        return float(refl), float(tran)


def layers():
    """Layers whose k mu0 stands from 3e-2 to 1e-7 off one on either side, and 400 anywhere (0.46: cloud, delta-scaled)."""
    draw = np.random.default_rng(7)
    rows = []
    for off in (3e-2, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7):
        for side in (-1, 1):
            for tau in (0.02, 0.2, 1.0, 4.0):
                for w, g in ((0.35, 0.0), (0.6, 0.0), (0.9, 0.46)):
                    g1, g2 = (8 - w * (5 + 3 * g)) / 4, 3 * w * (1 - g) / 4
                    rows.append((tau, w, g, (1 + side * off) / np.sqrt(g1 * g1 - g2 * g2)))
    rows += list(zip(10 ** draw.uniform(-3, 1, 400), 1 - 10 ** draw.uniform(-3, 0, 400),
                     np.where(draw.random(400) < 0.5, 0.0, 0.46), draw.uniform(0.1, 1.0, 400)))
    rows = np.array(rows, np.float32)
    return rows[rows[:, 3] <= 1.0]


def test_no_layer_is_special(monkeypatch):
    from test_rrtmg_sw_cuda import tables
    from woof.core import rrtmg_sw
    assemble = rrtmg_fast.sw_fast_source
    monkeypatch.setattr(rrtmg_fast, "sw_fast_source", lambda code, **k: assemble(code, **k) + PROBE)
    engine = rrtmg_sw.CudaSW(tables())
    rows = layers()
    given = [cp.asarray(rows[:, i]) for i in range(4)]
    refl, tran = cp.empty(len(rows), "f"), cp.empty(len(rows), "f")
    engine._fast().get_function("two_stream_probe")((len(rows) // 64 + 1,), (64,), (
        np.int32(len(rows)), engine.tab_gpu, *given, refl, tran))
    want = np.array([exact(*row) for row in rows])
    error = np.maximum(abs(cp.asnumpy(refl) - want[:, 0]), abs(cp.asnumpy(tran) - want[:, 1]))
    # 1.1e-4 is WRF's thin-layer series for the transmission, which every exponential of the layer shares.
    assert error.max() < 2e-4, f"layer {rows[error.argmax()]} is off by {error.max():.2e}"

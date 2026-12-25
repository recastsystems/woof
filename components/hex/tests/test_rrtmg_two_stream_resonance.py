"""The default run's shortwave two-stream layer where the sun's cosine meets the layer's own 1/k.

MPAS's reftra (module_ra_rrtmg_sw.F:2541-2821) divides the direct beam's reflectance and transmittance by 1 - (k mu0)^2,
which both numerators hold as well. The arithmetic divides it out only up to the errors of its two table exponentials, so
beside k mu0 = 1 a layer hands out a wrong share of the beam. The real unit is held to the same formula worked in 60
digits. Exact numerics keeps MPAS's text."""

import tempfile
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np
import pytest

from woof.hex.mpasphys import rrtmg_sw_v842 as sw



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


def test_exact_numerics_keeps_the_native_text(tmp_path):
    from importlib import resources
    kernels = Path(str(resources.files("woof.core"))) / "kernels"
    exact_text, default = (sw.module_source("", kernels, numerics) for numerics in ("strict", "fast"))
    assert "zrpp" in exact_text and "zkg3" not in exact_text
    assert "zkg3" in default and "zrpp" not in default


@pytest.mark.gpu
def test_no_layer_is_special(monkeypatch):
    cp = pytest.importorskip("cupy")
    from radiation_table_files import shortwave
    files = shortwave()
    if not files:
        pytest.skip("the RRTMG tables of the physics resources are not on this machine")
    monkeypatch.setattr(sw, "form", lambda numerics=None: "fast")  # the default run's text, whatever this process runs
    with tempfile.TemporaryDirectory() as folder:
        engine = sw.MPASShortwave.from_mpas_data(files[0], decoder=files[1], decoded_directory=Path(folder) / "decoded")
    rows, worst = layers(), (0.0, None)
    for cosine in np.unique(rows[:, 3]):
        some = rows[rows[:, 3] == cosine]
        tau, ssa, g = (cp.asarray(np.ascontiguousarray(some[:, i])) for i in range(3))
        out = engine.reftra_sw(g, cosine, tau, ssa, cp.ones(len(some), cp.int32))
        got = np.stack([cp.asnumpy(out["pref"]), cp.asnumpy(out["ptra"])], 1)
        for row, pair in zip(some, got):
            worst = max(worst, (float(abs(pair - exact(*row)).max()), tuple(map(float, row))), key=lambda x: x[0])
    # the direct beam's own word stays the table's, whose steps are 3e-4 of it
    assert worst[0] < 4e-4, f"layer (tau, omega, g, cosine) {worst[1]} is off by {worst[0]:.2e}"

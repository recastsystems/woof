"""EXPERIMENTAL, opt-in (3.0.16): ``WOOF_GFS_RRTMGP_W30=1``, another cloud form for GFS v17's RRTMGP.

NOAA's GFS draws McICA's overlap and cloud streams from one seed, so a 50% layer under cloud at
overlap 0.5 is sampled cloudy on 75% of the g-points, and hands McICA grid mean water, which
cloudy subcolumns then carry in place of the water in cloud.  The default keeps both, graded
against the Fortran (tests/test_gfs_radiation.py); the switch samples each layer at its own
fraction and divides the water by it.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from conftest import requires_gpu

KERNELS = Path(__file__).resolve().parents[1] / "woof" / "core" / "kernels"
UNITS = ("gfs_rrtmgp.cu", "gfs_rrtmgp_fast.cu")
OPTIONS = ("-std=c++14", "-DMAXLAY=60", "-DNGPT_LW=128", "-DNGPT_SW=112")


def _text(unit, w30):
    from woof.core import gfs_radiation_w30
    source = (KERNELS / unit).read_text(encoding="utf-8")
    return gfs_radiation_w30.apply(unit, source) if w30 else source


def test_off_by_default_and_the_diffs_still_fit(monkeypatch):
    """The breakage: an edit to an ordinary unit that moves a hunk would leave a half-applied form."""
    from woof.core import gfs_radiation_w30 as form
    for name in [k for k in os.environ if k.startswith(("GPUWM_", "WOOF_"))]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    from woof import numerics          # the test process itself runs strict
    monkeypatch.setattr(numerics, "_mode", "fast")
    for unit in UNITS:
        source = _text(unit, False)
        assert form.unit_source(unit, source) is source
        assert "w30_cloud" in _text(unit, True) and "w30_cloud" not in source
    monkeypatch.setenv(form.ENV, "1")
    assert form.enabled() is True
    monkeypatch.setenv("GPUWM_WRF_EXACT", "1")
    with pytest.raises(ValueError, match="refused under strict"):
        form.enabled()
    monkeypatch.delenv("GPUWM_WRF_EXACT")
    monkeypatch.setenv(form.ENV, "on")
    with pytest.raises(ValueError, match="takes 1 or 0"):
        form.enabled()


def test_the_standard_radiation_takes_the_form_too(monkeypatch):
    """The breakage: only the binary32 route composed it; the standard radiation radiated NOAA's cloud with the switch
    set."""
    from woof.core import gfs_radiation_w30 as form, gfs_v17_lid
    monkeypatch.delenv(gfs_v17_lid.ENV, raising=False)
    monkeypatch.setenv("WOOF_ICE_SIZE", "0")               # its own form of the same unit (tests/test_ice_size_gfs_v17.py)
    built = []
    monkeypatch.setattr(form, "attach", lambda rad: built.append(rad.nlay))

    class Radiation:
        def __init__(self, nlay):
            self.nlay = nlay

    monkeypatch.setattr(form, "enabled", lambda: True)
    gfs_v17_lid.build(Radiation, 55, numerics="fast", top_pa=1143.0)
    gfs_v17_lid.build(Radiation, 127, numerics="fast", top_pa=1.0)
    assert built == [59, 127]
    gfs_v17_lid.build(Radiation, 55, numerics="strict", top_pa=1143.0)
    monkeypatch.setattr(form, "enabled", lambda: False)
    gfs_v17_lid.build(Radiation, 55, numerics="fast", top_pa=1143.0)
    assert built == [59, 127]


def _coverage(unit, w30, fraction, overlap, ngpt=128, columns=32768, layers=4):
    import cupy as cp
    module = cp.RawModule(code=_text(unit, w30), options=OPTIONS)
    real = cp.float32 if "fast" in unit else cp.float64
    cf = cp.full((layers, columns), fraction, real)
    alpha = cp.full((layers, columns), overlap, real)
    active = cp.ones(columns, cp.int32)
    seeds = cp.asarray(np.random.default_rng(3).integers(1, 2**31 - 1, columns), cp.int32)
    words = (ngpt + 31) >> 5
    mask = cp.zeros(columns * layers * words, cp.uint32)
    size = (np.int32(columns), np.int32(layers), np.int32(ngpt))
    if "fast" in unit:
        from woof.core.gfs_radiation_fast import _mt_pow_table
        module.get_function("gfs_rad_mask_fast")(((columns + 3) // 4,), (128,),
            (*size, cp.asarray(_mt_pow_table()), seeds, cf, alpha, active, mask))
    else:
        module.get_function("gfs_rad_mask")(((columns + 63) // 64,), (64,),
                                            (*size, seeds, cf, alpha, active, mask))
    bits = np.unpackbits(cp.asnumpy(mask).view(np.uint8)).reshape(columns, layers, -1)
    return bits.sum(2).mean(0) / ngpt


@requires_gpu
@pytest.mark.parametrize("unit", UNITS)
def test_every_layer_is_sampled_at_its_own_fraction(unit):
    """NOAA's form samples a 50% layer at 75%; the switch samples it, and every other, at 50%."""
    assert _coverage(unit, False, 0.5, 0.5)[-1] == pytest.approx(0.75, abs=0.005)
    assert _coverage(unit, True, 0.5, 0.5) == pytest.approx([0.5] * 4, abs=0.005)
    assert _coverage(unit, True, 0.2, 0.9) == pytest.approx([0.2] * 4, abs=0.005)


_PROBE = r"""
extern "C" __global__ void probe(int n, const float* q, const float* rh, double* out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  float lw, iw, rw, sw;
  const float f = w30_paths(q[i], .25f * q[i], .5f * q[i], -1e-9f, 500.f, rh[i], 8e-3f, 100.f, lw, iw, rw, sw);
  out[5 * i] = f; out[5 * i + 1] = lw; out[5 * i + 2] = iw; out[5 * i + 3] = rw; out[5 * i + 4] = sw;
}
extern "C" __global__ void layer(int n, const float* tau, const float* g, const float* mu, double* out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  float R, T, r, t, b;
  w30_sw(tau[i], 1.f, g[i], mu[i], R, T, r, t, b);
  out[2 * i] = 1. - (double)R - (double)T; out[2 * i + 1] = 1. - (double)r - (double)t - (double)b;
}
"""


@requires_gpu
def test_cloudy_subcolumns_carry_the_grid_cells_water_and_layers_lose_no_light():
    import cupy as cp
    module = cp.RawModule(code=_text("gfs_rrtmgp_fast.cu", True) + _PROBE, options=OPTIONS)
    q, rh = (a.ravel().astype(np.float32) for a in np.meshgrid(np.geomspace(1e-9, 2e-3, 64), np.linspace(.1, 1., 16)))
    out = cp.zeros(5 * q.size)
    module.get_function("probe")(((q.size + 127) // 128,), (128,), (np.int32(q.size), cp.asarray(q), cp.asarray(rh), out))
    f, lw, iw, rw, sw = cp.asnumpy(out).reshape(-1, 5).T
    assert (f > 0).all() and (f <= 1).all()
    for path, part in ((lw, 1.0), (iw, 0.25), (rw, 0.5)):
        assert np.allclose(f * path, part * q * 500.0, rtol=1e-5)
    assert (sw == 0).all()          # a negative tracer holds no water
    tau, g, mu = (a.ravel().astype(np.float32) for a in np.meshgrid([2, 10, 50, 120], [0., .46], [.25, .5, .95]))
    lost = cp.zeros(2 * tau.size)
    module.get_function("layer")(((tau.size + 127) // 128,), (128,),
                                 (np.int32(tau.size), cp.asarray(tau), cp.asarray(g), cp.asarray(mu), lost))
    assert np.abs(cp.asnumpy(lost)).max() < 1e-6

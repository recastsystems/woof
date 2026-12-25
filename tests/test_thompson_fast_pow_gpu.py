"""WOOF_THOMPSON_FAST_POW on a card.

THE BREAKAGE THIS PREVENTS
--------------------------
* A rewritten power that is wrong rather than rounded differently: over a million log-spaced
  arguments across the ranges the call sites see, each binary64 product form must stay within
  8 units in the last place of the ``pow`` call it replaces, ``x * x * x`` within 8 of
  ``powf(x, 3.0f)``, and ``cbrtf`` within 1 of the true cube root.  ``powf(x, 1.0f / 3.0f)``
  raises to the binary32 one third (0.333333343), so it drifts from the cube root by up to
  |ln x| x 2^-24 / 3 relative (about 13 ulp at 1e24): the test bounds that drift too, so the cube-root
  sites are known to move by no more than the stock call's own exponent error.
* The switch reaching WRF's own reference columns with a different answer than the stock
  tolerances allow: the three active-collision columns (tests/fixtures/
  thompson-active-collision-corrected-racg.json) must still match WRF v4.6.1 within the same
  bounds the ordinary unit is held to, with the classic adapter's launches coming from the
  rewritten unit.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
try:
    _N = cp.cuda.runtime.getDeviceCount()
except Exception:                                     # pragma: no cover
    _N = 0
if not _N:
    pytest.skip("no CUDA device", allow_module_level=True)

pytestmark = pytest.mark.gpu

from woof.core import thompson_fast_pow as tfp  # noqa: E402

_FORMS = r'''
__device__ __forceinline__ double _th_pow3(double x) { return x * x * x; }
__device__ __forceinline__ double _th_pow4(double x) { double x2 = x * x; return x2 * x2; }
__device__ __forceinline__ double _th_pow_m5(double x) { double x2 = x * x; return 1.0 / (x2 * x2 * x); }
__device__ __forceinline__ double _th_pow2p5(double x) { return (x * x) * sqrt(x); }
__device__ __forceinline__ double _th_pow_m3p5(double x) { return 1.0 / ((x * x * x) * sqrt(x)); }
extern "C" __global__ void forms(const double* x, const float* xf, const float* xi,
                                 double* out, float* outf, long n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double v = x[i];
    out[10 * i + 0] = pow(v, 3.0);  out[10 * i + 1] = _th_pow3(v);
    out[10 * i + 2] = pow(v, 4.0);  out[10 * i + 3] = _th_pow4(v);
    out[10 * i + 4] = pow(v + 195.0, -5.0);  out[10 * i + 5] = _th_pow_m5(v + 195.0);
    out[10 * i + 6] = pow(v, 2.5);  out[10 * i + 7] = _th_pow2p5(v);
    out[10 * i + 8] = pow(v + 195.0, -3.5);  out[10 * i + 9] = _th_pow_m3p5(v + 195.0);
    float f = xf[i];
    outf[4 * i + 0] = powf(f, 1.0f / 3.0f);  outf[4 * i + 1] = cbrtf(f);
    float g = xi[i];
    outf[4 * i + 2] = powf(g, 3.0f);  outf[4 * i + 3] = g * g * g;
}
'''


def test_the_helpers_are_the_unit_helpers():
    for line in _FORMS.strip().splitlines()[:5]:
        assert line in tfp.HELPERS


def test_each_algebraic_form_stays_within_a_few_ulp_of_the_call_it_replaces():
    n = 1 << 20
    rng = np.random.default_rng(20261205)
    # Slopes (1/m) the product sites take: 1e2 .. 1e7.  Cube-root arguments (am * 6 * N / q and
    # the cloud slope's 1e8 * am_r * 2730 / rc): 1e-6 .. 1e24.  ils1 = 1 / (20.78 * ratio):
    # 1e-6 .. 1e4.
    x = 10.0 ** rng.uniform(2.0, 7.0, n)
    xf = (10.0 ** rng.uniform(-6.0, 24.0, n)).astype(np.float32)
    xi = (10.0 ** rng.uniform(-6.0, 4.0, n)).astype(np.float32)
    out = cp.empty(10 * n, cp.float64)
    outf = cp.empty(4 * n, cp.float32)
    k = cp.RawKernel(_FORMS, "forms", options=("-std=c++17",))
    k(((n + 255) // 256,), (256,),
      (cp.asarray(x), cp.asarray(xf), cp.asarray(xi), out, outf, np.int64(n)))
    o = cp.asnumpy(out).reshape(n, 5, 2)
    of = cp.asnumpy(outf).reshape(n, 2, 2)
    report = {}
    for j, name in enumerate(("pow3", "pow4", "pow_m5", "pow2p5", "pow_m3p5")):
        ref, new = o[:, j, 0], o[:, j, 1]
        ulp = np.abs(new - ref) / np.spacing(np.abs(ref))
        report[name] = (int(np.count_nonzero(new != ref)), float(ulp.max()))
    cube_ref, cube_new = of[:, 1, 0], of[:, 1, 1]
    assert np.isfinite(cube_ref).all() and np.isfinite(cube_new).all()
    ulp = (np.abs(cube_new.astype(np.float64) - cube_ref)
           / np.spacing(np.abs(cube_ref)).astype(np.float64))
    report["cube_f32"] = (int(np.count_nonzero(cube_new != cube_ref)), float(ulp.max()))
    # The cube roots against the true cube root of the binary32 argument.
    true = np.cbrt(xf.astype(np.float64))
    spacing = np.spacing(true.astype(np.float32)).astype(np.float64)
    cbrt_ulp = np.abs(of[:, 0, 1] - true) / spacing
    powf_ulp = np.abs(of[:, 0, 0] - true) / spacing
    drift = np.abs(np.log(xf.astype(np.float64))) * 2.0 ** -24 / 3.0 * true / spacing
    report["cbrtf_vs_powf"] = (int(np.count_nonzero(of[:, 0, 1] != of[:, 0, 0])),
                               float((np.abs(of[:, 0, 1].astype(np.float64) - of[:, 0, 0]) / spacing).max()))
    report["cbrtf_vs_true"] = (0, float(cbrt_ulp.max()))
    report["powf_third_vs_true"] = (0, float(powf_ulp.max()))
    print("differing of", n, "and largest ulp per form:", report)
    # Measured on an RTX 4090: the products at most 5 ulp from pow (x**-5 as one division of
    # four products), x * x * x 2 ulp from powf(x, 3.0f); cbrtf within 0.98 ulp of the cube
    # root, powf(x, 1/3f) up to 9.5 ulp from it, and the two up to 10 ulp apart.
    for name in ("pow3", "pow4", "pow_m5", "pow2p5", "pow_m3p5", "cube_f32"):
        assert report[name][1] <= 8.0, (name, report)
    assert cbrt_ulp.max() <= 1.0, report
    assert np.all(powf_ulp <= drift + 2.0), report


@pytest.mark.parametrize("name", ["saturated", "subsaturated", "supersaturated"])
def test_wrf_reference_columns_hold_with_the_rewritten_unit(monkeypatch, name):
    from test_thompson_active_collision import FIXTURE_CORRECTED_RACG, _column
    from woof import numerics
    from woof.core import kernels, microphysics, thompson

    monkeypatch.setattr(numerics, "_mode", None)
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    for var in ("GPUWM_WRF_EXACT", "WOOF_THOMPSON_F32", "GPUWM_FWD_SPEED"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv(tfp.ENV, "1")
    # The reference columns are WRF's own limiter; the closed one (on at a door, woof.core.thompson_closed)
    # moves them by design, so the powers are graded on WRF's.
    monkeypatch.setenv("WOOF_THOMPSON_CLOSED", "0")
    monkeypatch.setattr(tfp, "_MODULES", {})
    monkeypatch.setattr(thompson, "get_kernel", thompson.get_kernel)   # restored after the test
    units = []
    real = kernels.get_kernel
    monkeypatch.setattr(kernels, "get_kernel", lambda unit, func, *rest: units.append(unit) or real(unit, func, *rest))
    real_fast = tfp.get_kernel
    monkeypatch.setattr(tfp, "get_kernel",
                        lambda func, unit=tfp.UNIT: units.append(unit) or real_fast(func, unit))

    fixture = json.loads(FIXTURE_CORRECTED_RACG.read_text(encoding="utf-8"))
    case = next(c for c in fixture["cases"] if c["name"] == name)
    state, cfg = _column(cp, case)
    result = microphysics._apply_thompson(state, cfg, cfg.dt, refl_10cm_due=False)
    cp.cuda.Stream.null.synchronize()
    assert (tfp.UNIT in units or tfp.F32_UNIT in units) and "thompson" not in units, sorted(set(units))
    for field in ("qv", "qc", "qr", "qi", "qs", "qg", "nr", "ni", "thp"):
        actual = cp.asnumpy(getattr(state, field))[:, 0, 0]
        assert np.isfinite(actual).all()
        key = "theta_k" if field == "thp" else field + "_per_kg" if field in ("nr", "ni") else field
        expected = np.asarray([r[key] for r in case["after"]], np.float32)
        if field == "thp":
            np.testing.assert_allclose(actual, expected, rtol=0., atol=2 * np.spacing(expected).max())
        elif field in ("nr", "ni"):
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=.03)
        else:
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=3e-11)
    for field in ("rainncv", "snowncv", "graupelncv"):
        actual = float(cp.asnumpy(getattr(result, field))[0, 0])
        np.testing.assert_allclose(actual, case["surface"][field + "_mm"], rtol=1e-5, atol=5e-8)
